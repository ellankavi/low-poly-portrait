"""FastAPI server: POST /api/process, and the static frontend at /.

    uv run uvicorn app.main:app --reload
"""

import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .pipeline import NoFaceError, Pipeline, load_image

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["pipeline"] = Pipeline()  # loads all three CNNs once
    yield
    state.clear()


app = FastAPI(title="Head-preserving low-poly tessellation", lifespan=lifespan)


@app.middleware("http")
async def revalidate_frontend(request, call_next):
    """Make browsers revalidate the static frontend on every load (cheap 304s), so an
    old cached app.js never runs against a newer index.html."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _hex_color(value: str) -> tuple[int, int, int]:
    v = value.lstrip("#")
    if len(v) != 6:
        raise HTTPException(400, f"Bad colour {value!r}; use #rrggbb.")
    try:
        return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise HTTPException(400, f"Bad colour {value!r}; use #rrggbb.")


@app.post("/api/process")
def process(
    scene: Annotated[UploadFile, File(description="Scene photo to tessellate")],
    face: Annotated[UploadFile, File(description="Separate photo of the person to preserve")],
    face_index: Annotated[int | None, Form()] = None,
    threshold: Annotated[float, Form(ge=0, le=1)] = 0.5,
    head_scale: Annotated[float, Form(ge=1.2, le=4.0)] = 2.2,
    offset: Annotated[float, Form(ge=1.0, le=2.0, description="Outline area factor")] = 1.0,
    points: Annotated[int | None, Form(ge=3, le=200, description="On-curve points after offset")] = None,
    n_points: Annotated[int, Form(ge=50, le=20000, description="Triangle vertices")] = 1500,
    falloff: Annotated[float, Form(ge=0, le=3)] = 1.0,
    outline_width: Annotated[int, Form(ge=0, le=60)] = 8,
    outline_color: Annotated[str, Form()] = "#ffffff",
    cell_line_width: Annotated[int, Form(ge=0, le=12)] = 1,
    cell_line_color: Annotated[str, Form()] = "#ffffff",
    seed: Annotated[int | None, Form()] = None,
):
    """Sync handler: FastAPI runs it in a worker thread, so inference doesn't block the loop."""
    try:
        scene_img = load_image(scene.file.read())
        face_img = load_image(face.file.read())
    except UnidentifiedImageError:
        raise HTTPException(400, "Could not read one of the images.")

    try:
        r = state["pipeline"].process(
            scene_img, face_img, face_index=face_index, threshold=threshold, head_scale=head_scale,
            offset=offset, points=points, n_points=n_points, falloff=falloff,
            outline_width=outline_width, outline_color=_hex_color(outline_color),
            cell_line_width=cell_line_width, cell_line_color=_hex_color(cell_line_color), seed=seed)
    except NoFaceError as e:
        raise HTTPException(422, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))

    h, w = scene_img.shape[:2]
    matched = r.image is not None
    return {
        "scene_size": [w, h],
        "candidates": [{"box": c.face.box, "score": c.score} for c in r.match.candidates],
        "face_index": r.face_index,
        "matched": matched,
        "cached": r.cached,
        "result_png": _png_b64(r.image) if matched else None,
        "mask_png": _png_b64(r.keep_mask.astype(np.uint8) * 255) if matched else None,
        "bezier": r.bezier.round(2).tolist() if matched else None,
        "base_points": r.base_points,
        "offset_area_ratio": r.offset_area_ratio,
        "final_area_ratio": r.final_area_ratio,
    }


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
