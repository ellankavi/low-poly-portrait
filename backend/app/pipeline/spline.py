"""Closed cubic Bezier outline: fit to a mask, offset along normals, reduce points.

A curve is described by N on-curve points P (N, 2) treated as a closed
Catmull-Rom spline, which converts exactly to cubic Bezier segments
(N, 4, 2) = [p0, c1, c2, p3] per segment in (x, y) pixel coordinates; segment
i's p3 equals segment i+1's p0. The tangent at P_i is (P_{i+1} - P_{i-1}),
so the curve is C1-continuous.

Stages used by the pipeline:
    P    = fit_points(head_mask)            # base outline ("offset = 1")
    P2   = offset_for_area(P, factor)[0]    # move points along normals until area = factor × base
    segs = reduce_points(catmull_rom_bezier(P2), m)   # fewer points → flowier curve
"""

import cv2
import numpy as np


# ---- fitting ------------------------------------------------------------------

def _largest_contour(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("mask is empty")
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)


def _start_at_top(pts: np.ndarray) -> np.ndarray:
    """Rotate a closed point list to start at its topmost point (stable starting point)."""
    i = int(np.lexsort((pts[:, 0], pts[:, 1]))[0])
    return np.roll(pts, -i, axis=0)


def _resample_closed(pts: np.ndarray, n: int) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, cum[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, cum, closed[:, 0]), np.interp(t, cum, closed[:, 1])])


def _smooth_closed(pts: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        pts = (np.roll(pts, 1, axis=0) + 2 * pts + np.roll(pts, -1, axis=0)) / 4
    return pts


def default_point_count(perimeter: float) -> int:
    return int(np.clip(perimeter / 40, 24, 64))


def fit_points(mask: np.ndarray, n_points: int | None = None, smooth: int = 1) -> np.ndarray:
    """N on-curve points evenly spaced along the largest region's contour.

    n_points defaults to perimeter/40 clamped to [24, 64]; smooth = passes of a
    [1,2,1] filter (removes jagged parsing noise).
    """
    contour = _largest_contour(mask)
    if n_points is None:
        perimeter = cv2.arcLength(contour.astype(np.float32).reshape(-1, 1, 2), True)
        n_points = default_point_count(perimeter)
    return _smooth_closed(_resample_closed(_start_at_top(contour), n_points), smooth)


def catmull_rom_bezier(p: np.ndarray) -> np.ndarray:
    """Closed Catmull-Rom spline through points p → (N, 4, 2) cubic Bezier segments."""
    p_prev, p_next, p_next2 = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0), np.roll(p, -2, axis=0)
    c1 = p + (p_next - p_prev) / 6
    c2 = p_next - (p_next2 - p) / 6
    return np.stack([p, c1, c2, p_next], axis=1)


def mask_to_bezier(mask: np.ndarray, n_points: int | None = None, smooth: int = 1) -> np.ndarray:
    return catmull_rom_bezier(fit_points(mask, n_points, smooth))


# ---- sampling / measuring -------------------------------------------------------

def sample_bezier(segments: np.ndarray, samples_per_segment: int = 24) -> np.ndarray:
    """Densely sample the closed curve; returns (N*samples, 2) points."""
    t = np.linspace(0, 1, samples_per_segment, endpoint=False)[None, :, None]
    p0, c1, c2, p3 = (segments[:, i][:, None, :] for i in range(4))
    pts = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1
           + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p3)
    return pts.reshape(-1, 2)


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def curve_area(segments: np.ndarray) -> float:
    """Area enclosed by the curve (shoelace on a dense sampling)."""
    return abs(_signed_area(sample_bezier(segments)))


def curve_length(segments: np.ndarray) -> float:
    pts = sample_bezier(segments)
    return float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())


def bezier_to_mask(segments: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterise the region enclosed by the curve to a bool (H, W) mask."""
    shift = 4  # sub-pixel precision: coordinates in 1/16 px
    pts = np.round(sample_bezier(segments) * (1 << shift)).astype(np.int32)
    out = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(out, [pts], 1, lineType=cv2.LINE_8, shift=shift)
    return out.astype(bool)


# ---- offset -----------------------------------------------------------------------

def outward_normals(p: np.ndarray, smooth: int = 1) -> np.ndarray:
    """Unit normals to the Catmull-Rom tangent at each point, pointing outward.

    Lightly smoothed across neighbours so points in concave notches (neck, ears)
    don't cross each other when pushed out.
    """
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    n = np.column_stack([t[:, 1], -t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    # Orientation: flip if this direction shrinks the polygon.
    if abs(_signed_area(p + 1e-3 * n)) < abs(_signed_area(p)):
        n = -n
    for _ in range(smooth):
        n = np.roll(n, 1, axis=0) + 2 * n + np.roll(n, -1, axis=0)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n


def _outer_envelope(p: np.ndarray) -> np.ndarray:
    """Replace a self-intersecting closed curve by its outer boundary (same point count)."""
    segs = catmull_rom_bezier(p)
    pts = sample_bezier(segs)
    lo = np.floor(pts.min(axis=0)) - 2
    size = np.ceil(pts.max(axis=0) - lo).astype(int) + 3
    shift = 4
    m = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(m, [np.round((pts - lo) * (1 << shift)).astype(np.int32)], 1, shift=shift)
    contour = _largest_contour(m) + lo
    return _resample_closed(_start_at_top(contour), len(p))


def offset_points(p: np.ndarray, d: float, normals: np.ndarray | None = None) -> np.ndarray:
    """Move every on-curve point distance d along its outward normal."""
    if d == 0:
        return p.copy()
    n = outward_normals(p) if normals is None else normals
    q = p + d * n
    # A pair of neighbours whose order flipped means the curve folded over itself.
    if (np.einsum("ij,ij->i", np.roll(q, -1, axis=0) - q, np.roll(p, -1, axis=0) - p) <= 0).any():
        q = _outer_envelope(q)
    return q


def offset_for_area(p: np.ndarray, factor: float, tol: float = 1e-4) -> tuple[np.ndarray, float]:
    """Offset distance d such that the curve through the offset points encloses
    factor × the area of the curve through p. Returns (offset points, d).

    factor = 1 returns p unchanged.
    """
    if factor <= 1 + 1e-9:
        return p.copy(), 0.0
    base = catmull_rom_bezier(p)
    a0, length = curve_area(base), curve_length(base)
    target = factor * a0
    normals = outward_normals(p)

    def area_at(d):
        return curve_area(catmull_rom_bezier(offset_points(p, d, normals)))

    # Parallel-curve area A + L·d + πd² gives a good first guess.
    guess = (-length + np.sqrt(length ** 2 + 4 * np.pi * (factor - 1) * a0)) / (2 * np.pi)
    lo, hi = 0.0, max(guess * 1.5, 1.0)
    while area_at(hi) < target:
        lo, hi = hi, hi * 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if area_at(mid) < target:
            lo = mid
        else:
            hi = mid
        if (hi - lo) < tol * max(hi, 1):
            break
    d = (lo + hi) / 2
    return offset_points(p, d, normals), d


# ---- point reduction ---------------------------------------------------------------

def reduce_points(segments: np.ndarray, m: int | None) -> np.ndarray:
    """Refit the curve through m points spaced evenly along it.

    Fewer points → a smoother, flowier outline. m ≥ current count (or None)
    returns the curve unchanged.
    """
    if m is None or m >= len(segments):
        return segments
    m = max(int(m), 3)
    dense = _start_at_top(sample_bezier(segments, 32))
    return catmull_rom_bezier(_resample_closed(dense, m))
