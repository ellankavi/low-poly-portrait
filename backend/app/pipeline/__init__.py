"""End-to-end pipeline:

match face → head mask → base Bezier outline → offset (area ×factor) → reduce points
→ triangle mosaic (finest at the outline) → composite with white outline.
"""

import hashlib
import io
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps

from .composite import composite
from .detect import FaceDetector
from .match import DEFAULT_THRESHOLD, FaceMatcher, MatchResult, NoFaceError
from .parse import HeadParser
from .spline import (bezier_to_mask, catmull_rom_bezier, curve_area, fit_points,
                     offset_for_area, reduce_points)
from .triangles import triangle_mosaic

__all__ = ["Pipeline", "PipelineResult", "NoFaceError", "load_image", "MAX_SIDE"]

MAX_SIDE = 2048
CACHE_SIZE = 8


def get_device() -> str:
    """TESS_DEVICE env var overrides; otherwise MPS (Apple GPU) if available, else CPU."""
    if env := os.environ.get("TESS_DEVICE"):
        return env
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_image(data: bytes, max_side: int = MAX_SIDE) -> np.ndarray:
    """Decode image bytes to RGB uint8, honouring EXIF rotation and capping size."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.asarray(img)


def _digest(arr: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(arr).data, digest_size=16).hexdigest() + str(arr.shape)


@dataclass
class PipelineResult:
    match: MatchResult
    face_index: int | None          # face actually used (None → nothing rendered)
    image: np.ndarray | None = None  # final composite
    keep_mask: np.ndarray | None = None
    bezier: np.ndarray | None = None  # final (N, 4, 2) segments
    base_points: int | None = None    # point count of the un-reduced outline
    offset_area_ratio: float | None = None  # area after offset / base area (exact target)
    final_area_ratio: float | None = None   # area after point reduction / base area
    cached: bool = False              # CNN stage served from cache


class Pipeline:
    def __init__(self, device: str | None = None):
        device = device or get_device()
        self.device = device
        self.detector = FaceDetector()
        self.matcher = FaceMatcher(self.detector, device=device)
        self.parser = HeadParser(device=device)
        self._lock = threading.Lock()  # models and cache are shared; serialise access
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()

    def _cnn_stage(self, scene, reference, face_index, threshold, head_scale):
        """Face match + head mask, memoised so slider changes skip the CNNs."""
        key = (_digest(scene), _digest(reference), face_index, round(threshold, 4), round(head_scale, 4))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return *self._cache[key], True
            match = self.matcher.match(scene, reference, threshold)
            idx = match.best_index if face_index is None else face_index
            head = None
            if idx is not None:
                if not 0 <= idx < len(match.candidates):
                    raise ValueError(f"face_index {idx} out of range (0..{len(match.candidates) - 1})")
                head = self.parser.head_mask(scene, match.candidates[idx].face.box, scale=head_scale)
                if not head.any():
                    raise NoFaceError("Could not segment the head of the matched face.")
            self._cache[key] = (match, idx, head)
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
            return match, idx, head, False

    def process(self, scene: np.ndarray, reference: np.ndarray, *,
                face_index: int | None = None, threshold: float = DEFAULT_THRESHOLD,
                head_scale: float = 2.2, offset: float = 1.0, points: int | None = None,
                n_points: int = 1500, falloff: float = 1.0,
                outline_width: int = 8, outline_color=(255, 255, 255),
                cell_line_width: int = 1, cell_line_color=(255, 255, 255),
                seed: int | None = None) -> PipelineResult:
        """Run everything. If face_index is None the best match above threshold is used;
        if no face is confident enough, returns candidates only (image=None).

        offset: 1 = fitted outline; 2 = outline pushed out along its normals until it
        encloses twice the area. points: on-curve point count after offsetting
        (None = keep all). n_points: triangle vertices for the background.
        """
        match, idx, head, cached = self._cnn_stage(scene, reference, face_index, threshold, head_scale)
        if idx is None:
            return PipelineResult(match, None, cached=cached)

        base = fit_points(head)
        base_area = curve_area(catmull_rom_bezier(base))
        moved, _ = offset_for_area(base, offset)
        offset_segs = catmull_rom_bezier(moved)
        bezier = reduce_points(offset_segs, points)
        keep = bezier_to_mask(bezier, head.shape)

        mosaic, _, _ = triangle_mosaic(scene, n_points, falloff=falloff, focus_mask=keep,
                                       outline=bezier, cell_line_width=cell_line_width,
                                       cell_line_color=cell_line_color, seed=seed)
        image = composite(scene, mosaic, keep, bezier, outline_width=outline_width,
                          outline_color=outline_color)
        return PipelineResult(match, idx, image, keep, bezier, base_points=len(base),
                              offset_area_ratio=curve_area(offset_segs) / base_area,
                              final_area_ratio=curve_area(bezier) / base_area, cached=cached)
