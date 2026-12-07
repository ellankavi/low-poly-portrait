"""Fast tests for the non-CNN stages (no model weights needed)."""

import cv2
import numpy as np
import pytest

from app.pipeline.composite import composite, outline_alpha
from app.pipeline.spline import (bezier_to_mask, catmull_rom_bezier, curve_area, fit_points,
                                 mask_to_bezier, offset_for_area, offset_points, outward_normals,
                                 reduce_points, sample_bezier)
from app.pipeline.triangles import triangle_mosaic


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return cv2.resize(rng.integers(0, 255, (12, 16, 3), dtype=np.uint8), (320, 240),
                      interpolation=cv2.INTER_CUBIC)


@pytest.fixture
def blob_mask():
    m = np.zeros((240, 320), np.uint8)
    cv2.ellipse(m, (160, 110), (60, 80), 15, 0, 360, 1, -1)
    cv2.circle(m, (200, 50), 30, 1, -1)  # bump, like hair
    return m.astype(bool)


@pytest.fixture
def head_with_neck():
    m = np.zeros((400, 400), np.uint8)
    cv2.circle(m, (200, 180), 80, 1, -1)
    cv2.rectangle(m, (175, 240), (225, 330), 1, -1)  # concave notches either side of the neck
    return m.astype(bool)


def assert_closed_c1(segs):
    assert np.allclose(segs[:, 3], np.roll(segs[:, 0], -1, axis=0))
    assert np.allclose(segs[:, 1] - segs[:, 0], np.roll(segs[:, 3] - segs[:, 2], 1, axis=0))


# ---- spline ---------------------------------------------------------------------

def test_spline_closed_and_area(blob_mask):
    segs = mask_to_bezier(blob_mask)
    assert segs.shape[1:] == (4, 2)
    assert_closed_c1(segs)
    area = bezier_to_mask(segs, blob_mask.shape).sum()
    assert abs(area - blob_mask.sum()) / blob_mask.sum() < 0.05


def test_spline_point_count(blob_mask):
    assert len(mask_to_bezier(blob_mask, n_points=30)) == 30
    assert len(sample_bezier(mask_to_bezier(blob_mask, n_points=30), 10)) == 300


def test_offset_one_is_identity(blob_mask):
    p = fit_points(blob_mask)
    q, d = offset_for_area(p, 1.0)
    assert d == 0 and np.array_equal(p, q)
    assert reduce_points(catmull_rom_bezier(q), None) is not None
    assert np.array_equal(reduce_points(catmull_rom_bezier(q), len(p)), catmull_rom_bezier(p))


@pytest.mark.parametrize("factor", [1.1, 1.5, 2.0])
def test_offset_hits_area(head_with_neck, factor):
    p = fit_points(head_with_neck)
    a0 = curve_area(catmull_rom_bezier(p))
    q, d = offset_for_area(p, factor)
    assert d > 0
    assert abs(curve_area(catmull_rom_bezier(q)) / a0 - factor) < 0.01 * factor
    assert_closed_c1(catmull_rom_bezier(q))


def test_offset_area_monotonic(head_with_neck):
    p = fit_points(head_with_neck)
    areas = [curve_area(catmull_rom_bezier(offset_points(p, d))) for d in range(0, 60, 5)]
    assert all(b > a for a, b in zip(areas, areas[1:]))


def test_offset_moves_along_normals_on_circle():
    m = np.zeros((300, 300), np.uint8)
    cv2.circle(m, (150, 150), 80, 1, -1)
    p = fit_points(m.astype(bool), n_points=32, smooth=0)
    n = outward_normals(p)
    q = offset_points(p, 20.0)
    assert np.allclose(q - p, 20.0 * n)
    # On a circle the normal is radial: same angle, larger radius.
    rp, rq = p - 150, q - 150
    assert np.allclose(np.arctan2(rp[:, 1], rp[:, 0]), np.arctan2(rq[:, 1], rq[:, 0]), atol=0.05)
    assert (np.linalg.norm(rq, axis=1) > np.linalg.norm(rp, axis=1) + 18).all()


@pytest.mark.parametrize("m", [6, 10, 16])
def test_reduce_points(head_with_neck, m):
    segs = catmull_rom_bezier(offset_for_area(fit_points(head_with_neck), 1.5)[0])
    r = reduce_points(segs, m)
    assert len(r) == m
    assert_closed_c1(r)
    assert abs(curve_area(r) / curve_area(segs) - 1) < 0.10


# ---- triangles / composite ----------------------------------------------------------

def test_mosaic_covers_and_flat(img):
    out, labels, verts = triangle_mosaic(img, 300, cell_line_width=0, seed=1)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert (labels >= 0).all()
    for lab in np.unique(labels)[:30]:
        assert len(np.unique(out[labels == lab], axis=0)) == 1


def test_mosaic_lines(img):
    plain, _, _ = triangle_mosaic(img, 200, cell_line_width=0, seed=1)
    lined, _, _ = triangle_mosaic(img, 200, cell_line_width=1, cell_line_color=(255, 255, 255), seed=1)
    changed = (lined != plain).any(axis=2)
    assert changed.mean() > 0.05
    assert (lined[changed].astype(int).sum(1) >= plain[changed].astype(int).sum(1)).all()  # lighter


def test_triangles_finer_near_focus_and_none_inside():
    big = np.full((400, 600, 3), 128, np.uint8)
    focus = np.zeros((400, 600), np.uint8)
    cv2.circle(focus, (300, 200), 40, 1, -1)
    focus = focus.astype(bool)
    segs = mask_to_bezier(focus)
    _, labels, verts = triangle_mosaic(big, 800, falloff=1.0, edge_weight=0, focus_mask=focus,
                                       outline=segs, seed=4)
    # No sampled vertices strictly inside the preserved region (curve vertices sit on its edge).
    inner = cv2.erode(focus.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    vi = verts.round().astype(int)
    assert not inner[vi[:, 1], vi[:, 0]].any()
    # Triangle size grows with distance from the focus.
    sizes = np.bincount(labels.ravel())
    ys, xs = np.mgrid[0:400, 0:600]
    dist = np.hypot(xs - 300, ys - 200)
    near = np.median(sizes[labels[(dist > 50) & (dist < 90)]])
    far = np.median(sizes[labels[dist > 220]])
    assert far > 4 * near


def test_composite_outline_centred_and_kept_pixels_exact(img, blob_mask):
    mosaic, _, _ = triangle_mosaic(img, 200, seed=1)
    segs = mask_to_bezier(blob_mask)
    keep = bezier_to_mask(segs, blob_mask.shape)
    out = composite(img, mosaic, keep, segs, outline_width=6, outline_color=(255, 255, 255))
    band = outline_alpha(segs, keep.shape, 6) > 0
    assert (out[keep & ~band] == img[keep & ~band]).all()
    assert (band & keep).any() and (band & ~keep).any()  # centred: covers both sides
    solid = outline_alpha(segs, keep.shape, 6) == 255
    assert (out[solid] == 255).all()
