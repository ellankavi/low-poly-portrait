"""Low-poly Delaunay triangle mosaic, finest next to the preserved head.

Images are RGB uint8 arrays of shape (H, W, 3) throughout the pipeline.
"""

import cv2
import numpy as np
from scipy.spatial import Delaunay

from .spline import _resample_closed, sample_bezier

_SHIFT = 4  # sub-pixel precision for OpenCV drawing (1/16 px)


def density_map(img: np.ndarray, focus_mask: np.ndarray | None = None, falloff: float = 1.0,
                edge_weight: float = 0.3) -> np.ndarray:
    """Relative vertex density per pixel (sums to 1).

    Radial term: (1 + dist/r0) ** (-2·falloff), where dist is the distance from
    focus_mask's boundary and r0 its equivalent radius. Triangle edge length
    scales like density^-1/2, so falloff=1 makes triangles grow roughly linearly
    with distance from the face. Edge term: Sobel magnitude, so image detail
    attracts extra vertices.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    mag = cv2.GaussianBlur(mag, (0, 0), sigmaX=max(h, w) / 300)
    mean = mag.mean()
    edge = mag / mean if mean > 0 else np.ones_like(mag)
    p = (1 - edge_weight) + edge_weight * edge

    if focus_mask is not None and focus_mask.any() and falloff > 0:
        dist = cv2.distanceTransform((~focus_mask).astype(np.uint8), cv2.DIST_L2, 5)
        r0 = np.sqrt(focus_mask.sum() / np.pi)
        p = p * (1 + dist / r0) ** (-2 * falloff)
    return (p / p.sum()).astype(np.float64)


def _spacing(density: np.ndarray, n: int, xy: np.ndarray) -> np.ndarray:
    """Expected distance between neighbouring vertices at points xy."""
    h, w = density.shape
    xi = np.clip(xy[:, 0].round().astype(int), 0, w - 1)
    yi = np.clip(xy[:, 1].round().astype(int), 0, h - 1)
    return 1 / np.sqrt(np.maximum(n * density[yi, xi], 1e-12))


def border_points(density: np.ndarray, n: int) -> np.ndarray:
    """Points along the frame, spaced to match the local vertex density."""
    h, w = density.shape
    pts = []
    for (x0, y0), (x1, y1) in [((0, 0), (w - 1, 0)), ((w - 1, 0), (w - 1, h - 1)),
                               ((w - 1, h - 1), (0, h - 1)), ((0, h - 1), (0, 0))]:
        start, end = np.array([x0, y0], float), np.array([x1, y1], float)
        length = np.linalg.norm(end - start)
        t = 0.0
        while t < length:
            q = start + (end - start) * (t / length)
            pts.append(q)
            t += float(np.clip(_spacing(density, n, q[None])[0], 3, length / 2))
    return np.array(pts)


def curve_points(segments: np.ndarray, density: np.ndarray, n: int) -> np.ndarray:
    """Vertices along the outline at the local vertex spacing, so the mesh hugs it."""
    dense = sample_bezier(segments, 32)
    length = float(np.linalg.norm(dense - np.roll(dense, -1, axis=0), axis=1).sum())
    spacing = float(np.median(_spacing(density, n, dense)))
    count = int(np.clip(length / max(spacing, 2), 8, 2000))
    return _resample_closed(dense, count)


def sample_vertices(density: np.ndarray, n: int, exclude_mask: np.ndarray | None,
                    rng: np.random.Generator) -> np.ndarray:
    h, w = density.shape
    p = density.ravel().copy()
    if exclude_mask is not None:
        p[exclude_mask.ravel()] = 0
    p /= p.sum()
    idx = rng.choice(h * w, size=n, p=p)
    ys, xs = np.divmod(idx, w)
    return np.column_stack([xs, ys]).astype(np.float64) + rng.random((n, 2)) - 0.5


def _blend(img: np.ndarray, alpha: np.ndarray, color) -> np.ndarray:
    a = (alpha.astype(np.float32) / 255)[..., None]
    return (img * (1 - a) + np.array(color, np.float32) * a).round().astype(np.uint8)


def triangle_mosaic(img: np.ndarray, n_points: int = 1500, *, falloff: float = 1.0,
                    edge_weight: float = 0.3, focus_mask: np.ndarray | None = None,
                    outline: np.ndarray | None = None, cell_line_width: int = 1,
                    cell_line_color=(255, 255, 255), seed: int | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render img as flat-coloured Delaunay triangles.

    focus_mask (bool H×W): the preserved region. Triangles are finest at its
    edge, no vertices are placed inside it, and its pixels don't contribute to
    triangle colours. outline: Bezier segments whose curve gets vertices along it.
    Returns (mosaic, labels (H, W) triangle index, vertices (V, 2)).
    """
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    density = density_map(img, focus_mask, falloff, edge_weight)

    parts = [sample_vertices(density, n_points, focus_mask, rng), border_points(density, n_points)]
    if outline is not None:
        parts.append(curve_points(outline, density, n_points))
    verts = np.vstack(parts)
    verts[:, 0] = verts[:, 0].clip(0, w - 1)
    verts[:, 1] = verts[:, 1].clip(0, h - 1)
    verts = np.unique(np.round(verts, 2), axis=0)
    tris = Delaunay(verts).simplices

    labels = np.full((h, w), -1, np.int32)
    fixed = np.round(verts * (1 << _SHIFT)).astype(np.int32)
    for i, tri in enumerate(tris):
        cv2.fillPoly(labels, [fixed[tri]], int(i), lineType=cv2.LINE_8, shift=_SHIFT)
    if (labels < 0).any():  # rounding slivers at the frame edge
        ys, xs = np.nonzero(labels < 0)
        labels[ys, xs] = Delaunay(verts).find_simplex(np.column_stack([xs, ys]).astype(float)).clip(0)

    n = len(tris)
    flat_labels = labels.ravel()
    flat_img = img.reshape(-1, 3).astype(np.float64)
    weights = np.ones(h * w) if focus_mask is None else (~focus_mask).ravel().astype(np.float64)
    counts = np.bincount(flat_labels, weights=weights, minlength=n)
    sums = np.stack([np.bincount(flat_labels, weights=flat_img[:, c] * weights, minlength=n)
                     for c in range(3)], axis=1)
    empty = counts == 0  # triangles entirely inside the preserved region
    if empty.any():
        all_counts = np.bincount(flat_labels, minlength=n)
        all_sums = np.stack([np.bincount(flat_labels, weights=flat_img[:, c], minlength=n)
                             for c in range(3)], axis=1)
        counts[empty], sums[empty] = all_counts[empty], all_sums[empty]
    colors = (sums / np.maximum(counts, 1)[:, None]).round().clip(0, 255).astype(np.uint8)
    out = colors[labels]

    if cell_line_width > 0:
        edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]),
                                  axis=1), axis=0)
        alpha = np.zeros((h, w), np.uint8)
        cv2.polylines(alpha, list(fixed[edges]), False, 255, thickness=cell_line_width,
                      lineType=cv2.LINE_AA, shift=_SHIFT)
        out = _blend(out, alpha, cell_line_color)
    return out, labels, verts
