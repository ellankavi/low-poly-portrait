"""Tests that run the pretrained CNNs (downloads weights on first run; a few seconds).

Uses scikit-image's public-domain `astronaut` portrait. Put your own photo pairs in
tests/fixtures/<name>/{scene,face}.jpg (gitignored) to also test real separate photos.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from skimage import data

from app.pipeline import NoFaceError, Pipeline, load_image
from app.pipeline.composite import outline_alpha

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def pipeline():
    return Pipeline()


@pytest.fixture(scope="module")
def astronaut():
    scene = data.astronaut()
    # A different-looking reference: tight crop, mirrored, rescaled.
    face = np.asarray(Image.fromarray(scene[20:230, 120:300])
                      .transpose(Image.FLIP_LEFT_RIGHT).resize((270, 315)))
    return scene, face


def test_detect_finds_face(pipeline, astronaut):
    faces, crops = pipeline.detector.detect(astronaut[0])
    assert len(faces) == 1 and crops.shape == (1, 3, 160, 160)
    x1, y1, x2, y2 = faces[0].box
    assert 150 < (x1 + x2) / 2 < 300 and 50 < (y1 + y2) / 2 < 200


def test_match_same_person(pipeline, astronaut):
    m = pipeline.matcher.match(*astronaut)
    assert m.best_index == 0 and m.candidates[0].score > 0.8


def test_no_face_raises(pipeline, astronaut):
    blank = np.full((200, 200, 3), 127, np.uint8)
    with pytest.raises(NoFaceError):
        pipeline.matcher.match(astronaut[0], blank)


def test_head_mask_includes_hair_above_face(pipeline, astronaut):
    scene = astronaut[0]
    box = pipeline.detector.detect(scene)[0][0].box
    head = pipeline.parser.head_mask(scene, box)
    x1, y1, x2, y2 = map(int, box)
    assert head[(y1 + y2) // 2, (x1 + x2) // 2]   # face centre
    assert head[: y1].any()                          # hair above the face box
    assert not head[350:].any()                      # nothing down on the suit


def test_full_pipeline(pipeline, astronaut):
    r = pipeline.process(*astronaut, n_points=400, offset=1.5, points=10, seed=0)
    assert r.image.shape == astronaut[0].shape
    assert len(r.bezier) == 10 and abs(r.offset_area_ratio - 1.5) < 0.015
    # Kept pixels are original except under the outline (centred on the curve).
    inner = r.keep_mask & (outline_alpha(r.bezier, r.keep_mask.shape, 8) == 0)
    assert inner.sum() > 0.8 * r.keep_mask.sum()
    assert (r.image[inner] == astronaut[0][inner]).all()


def test_threshold_unmatched_returns_candidates(pipeline, astronaut):
    r = pipeline.process(*astronaut, threshold=1.01)
    assert r.image is None and r.face_index is None and len(r.match.candidates) == 1


@pytest.mark.parametrize("case", sorted(p for p in FIXTURES.glob("*") if p.is_dir()) or [None])
def test_user_fixture_pairs(pipeline, case):
    if case is None:
        pytest.skip("no photo pairs in tests/fixtures/")
    scene = load_image(next(case.glob("scene.*")).read_bytes())
    face = load_image(next(case.glob("face.*")).read_bytes())
    r = pipeline.process(scene, face, n_points=500, seed=0)
    assert r.image is not None, f"no confident match; scores {[c.score for c in r.match.candidates]}"


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_api(astronaut):
    from app.main import app
    with TestClient(app) as client:
        files = {"scene": ("s.png", _png(astronaut[0])), "face": ("f.png", _png(astronaut[1]))}
        r = client.post("/api/process", files=files, data={"n_points": 300, "seed": 0})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["matched"] and body["face_index"] == 0
        assert len(body["bezier"]) == body["base_points"] >= 24

        # Same images, new outline settings: CNN stage comes from the cache.
        r = client.post("/api/process", files=files,
                        data={"n_points": 300, "seed": 0, "offset": 2, "points": 8, "outline_width": 12})
        body = r.json()
        assert r.status_code == 200 and body["cached"] and len(body["bezier"]) == 8
        assert abs(body["offset_area_ratio"] - 2) < 0.02

        r = client.post("/api/process", files=files, data={"offset": 2.5})
        assert r.status_code == 422  # out of range
        assert body["scene_size"] == [512, 512]

        blank = _png(np.full((100, 100, 3), 127, np.uint8))
        r = client.post("/api/process", files={"scene": ("s.png", _png(astronaut[0])),
                                               "face": ("f.png", blank)})
        assert r.status_code == 422

        assert client.get("/").status_code == 200
