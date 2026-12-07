# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A web app that takes a **scene photo** and a **separate face photo of one person**. It renders the scene as low-poly Delaunay triangles (finest near the face, growing with distance) and keeps that person's whole head (face + hair) as the original pixels, inside a closed white Bezier outline. The target look (from a reference image the owner made, not in the repo): thin white triangle edges, fine triangles around the person, and a thick, flowing white outline around the head. The backend is Python (FastAPI + PyTorch). The frontend is plain static HTML/JS served by the backend. A possible iOS client later would call the same stateless `POST /api/process` endpoint.

The owner is using this project to practise CNN pipelines, so prefer clear PyTorch code over opaque one-call libraries.

## Commands

All Python commands run from `backend/` (uv project, Python 3.12 pinned in `backend/.python-version`).

```bash
uv sync                                         # install deps
uv run uvicorn app.main:app --reload            # dev server → http://localhost:8000
uv run pytest                                   # all tests (~4 s; first run downloads weights)
uv run pytest tests/test_geometry.py            # fast, no CNNs
uv run pytest tests/test_models.py::test_api    # single test
uv run python -m app.cli SCENE FACE -o out.png --debug   # run pipeline on files; --debug writes out.debug.png overlay
```

`TESS_DEVICE=cpu|mps` overrides device selection (default: MPS if available).

## Pipeline architecture

`app/pipeline/__init__.py::Pipeline.process` runs the stages in order. Images are RGB uint8 `(H, W, 3)` numpy arrays everywhere, and inputs are capped at 2048 px by `load_image` (which also applies EXIF rotation).

1. `detect.py`: MTCNN (facenet-pytorch) finds faces, returning boxes, landmarks and 160×160 crops. Always runs on CPU.
2. `match.py`: InceptionResnetV1 (VGGFace2) embeds the crops. The reference face's embedding is compared against every scene face by cosine similarity. Below `threshold` (default 0.5), `best_index` is None, the API returns `matched: false` plus candidates, and the UI asks the user to click a face, then resends with `face_index`.
3. `parse.py`: BiSeNet face parsing (`app/models/bisenet.py`, 19 CelebAMask-HQ classes) runs on a square crop around the face box. `head_scale` sets the crop size, and the crop is shifted up to include hair. The mask keeps the head classes (`HEAD_CLASSES`), then keeps only the connected component overlapping the matched face (other heads can fall inside the crop) and fills holes.
4. `spline.py`: outline geometry. A curve is N on-curve points P treated as a closed Catmull-Rom spline (tangent at P_i = P_{i+1} − P_{i−1}), which converts to cubic Bezier segments `(N, 4, 2)` = `[p0, c1, c2, p3]`.
   - `fit_points`: the mask contour resampled to N points (perimeter/40, clamped to [24, 64]), starting at the topmost point. This is the base outline (offset = 1).
   - `offset_for_area`: moves points along smoothed outward normals by d, found by bisection so that area = `offset` × base area (offset 1–2). If neighbouring points flip order (a fold in a concave notch), the outer envelope is taken instead.
   - `reduce_points`: refits through `points` evenly spaced samples of the offset curve, making it flowier. The area rule applies **before** reduction (user decision), so the final area can drift a few percent. `final_area_ratio` reports it.
   - The rasterised final curve is the authoritative "keep" mask.
5. `triangles.py`: vertex density is `(1 + dist/r0)^(-2·falloff)` × Sobel edge term, where dist is the distance from the keep mask and r0 the keep region's equivalent radius. No vertices are placed inside the keep mask. Extra vertices go along the outline and the frame border at the local spacing. Then Delaunay, a label map via `cv2.fillPoly` per triangle, mean colour per triangle (excluding keep pixels), and anti-aliased cell lines (`cell_line_width`, white by default).
6. `composite.py`: original pixels inside the keep mask, mosaic outside. The outline is then alpha-blended **centred** on the curve (`outline_width`, white), independent of the cell lines. Kept pixels outside the outline band are byte-identical to the input.

`Pipeline._cnn_stage` memoises match + head mask (LRU of 8, keyed by image-content hash, `face_index`, `threshold` and `head_scale`). Slider changes therefore only redo geometry and triangles (~0.7 s on a 12 MP photo). The frontend re-renders on slider input (400 ms debounce) with a fixed per-image-pair `seed`, so triangles don't jump.

Models load once in the FastAPI lifespan. `Pipeline` holds a lock around the CNN stage and cache because the handler is sync and runs in a threadpool.

## Gotchas

- `bisenet.py` attribute names are state-dict keys for `79999_iter.pth` (loaded with `strict=True`). Don't rename modules.
- `facenet-pytorch` pins old torch/numpy/pillow. `[tool.uv] override-dependencies` in `pyproject.toml` lifts those pins deliberately, and the code works with current versions.
- Weights: BiSeNet downloads to `backend/weights/` on first use (gitignored). The FaceNet weights go to the torch hub cache.
- Bezier coordinates in the API response are in the server's (possibly downscaled) image space. `scene_size` gives that space, and the frontend draws in it.
- `index.html` and `app.js` must stay in sync: `app.js` looks up control ids with `$(...)` at load, so a missing id throws and no handlers get attached (symptom: "Tessellate does nothing" with no POST in the server log). A middleware in `main.py` sends `Cache-Control: no-cache` for non-API paths so browsers don't run a stale cached `app.js`. Keep it. After changing the frontend, users may still need one hard reload (Cmd+Shift+R).
- The dev server needs a restart for backend changes unless started with `--reload`. Frontend files are served straight from disk.
- Personal photo pairs for testing go in `backend/tests/fixtures/<name>/{scene,face}.<ext>` (gitignored). `test_user_fixture_pairs` picks them up.
