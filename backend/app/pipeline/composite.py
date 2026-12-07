"""Combine the original image (inside the outline) with the mosaic (outside)."""

import cv2
import numpy as np

from .spline import sample_bezier
from .triangles import _blend

_SHIFT = 4


def outline_alpha(segments: np.ndarray, shape: tuple[int, int], width: int) -> np.ndarray:
    """Anti-aliased coverage (uint8) of a closed line of `width` px centred on the curve."""
    alpha = np.zeros(shape, np.uint8)
    if width > 0:
        pts = np.round(sample_bezier(segments) * (1 << _SHIFT)).astype(np.int32)
        cv2.polylines(alpha, [pts], True, 255, thickness=width, lineType=cv2.LINE_AA, shift=_SHIFT)
    return alpha


def composite(original: np.ndarray, mosaic: np.ndarray, keep_mask: np.ndarray,
              segments: np.ndarray | None = None, outline_width: int = 8,
              outline_color=(255, 255, 255)) -> np.ndarray:
    """Original pixels where keep_mask is True, mosaic elsewhere, then the
    outline drawn centred on the curve. Kept pixels outside the line band are
    exactly the original."""
    out = np.where(keep_mask[..., None], original, mosaic)
    if segments is not None and outline_width > 0:
        out = _blend(out, outline_alpha(segments, keep_mask.shape, outline_width), outline_color)
    return out
