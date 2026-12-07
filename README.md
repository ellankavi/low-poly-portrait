# Low-Poly Portrait

Turn a photo into a low-poly triangle mosaic while keeping one person's head exactly as it was, framed by a smooth white outline.

You give it two images:

1. **Scene photo**: the picture to tessellate. It can contain several people.
2. **Face photo**: a separate photo of the person whose head should stay untouched.

The app finds that person in the scene, cuts out their head (face and hair), draws a Bezier curve around it, and turns everything else into triangles that are small near the face and grow larger farther away.

Everything runs on your own computer. Images are never uploaded anywhere.

## How it works

| Step                | What happens                                                                                             | Model                                                |
| ------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 1. Find faces       | Detects every face in both photos                                                                        | MTCNN (pretrained CNN)                               |
| 2. Match the person | Converts each face to a 512-number "fingerprint" and picks the scene face most similar to the face photo | FaceNet / InceptionResnetV1 (pretrained on VGGFace2) |
| 3. Cut out the head | Labels face, hair, ears, etc. pixel by pixel around the matched face                                     | BiSeNet face parsing (pretrained on CelebAMask-HQ)   |
| 4. Outline          | Fits a closed cubic Bezier curve to the head, which you can then enlarge and simplify                    | —                                                    |
| 5. Tessellate       | Delaunay triangles, each filled with the average colour beneath it                                       | —                                                    |
| 6. Combine          | Original pixels inside the curve, triangles outside, white outline on top                                | —                                                    |

No model training is needed: all three networks come pretrained.

## Running it locally

### Requirements

- macOS, Linux or Windows (tested on macOS with Apple Silicon)
- [uv](https://docs.astral.sh/uv/getting-started/installation/), the Python package manager. It installs the right Python version (3.12) for you.
- About 2 GB of free disk space (PyTorch plus model weights)
- An internet connection the first time, to download packages and model weights

### Setup

```bash
git clone https://github.com/ellankavi/low-poly-portrait.git
cd low-poly-portrait/backend
uv sync
```

### Start the web app

```bash
cd backend
uv run uvicorn app.main:app
```

Open **http://localhost:8000** in your browser.

The first time you process an image, the model weights download (about 160 MB): FaceNet goes to the PyTorch cache, and BiSeNet goes to `backend/weights/`. Later starts are quick.

Stop the server with **Ctrl+C**.

### Using the web app

1. Drop (or click to choose) a **scene photo** and a **face photo**.
2. Click **Tessellate**. The first run takes a few seconds.
3. Adjust the sliders. The image re-renders automatically, usually in under a second, because face detection and head segmentation are cached.
4. Click **Download PNG** to save the result.

If the app can't confidently match the face photo to anyone in the scene, it shows the scene with every detected face boxed. Click the right person and it carries on.

Two checkboxes above the result help while tuning:

- **Bezier outline** shows the curve with its control points (magenta) and handles (white).
- **Detected faces** shows every face found, with its similarity score.

### Command line (no browser)

```bash
cd backend
uv run python -m app.cli path/to/scene.jpg path/to/face.jpg -o result.png --offset 1.5 --points 12
```

Add `--debug` to also write `result.debug.png`. It shows the detected faces with their scores, the head region and the Bezier control points.

## Options

Each option is available as a slider in the web app, a flag on the command line, and a form field of the `POST /api/process` endpoint.

### Head outline

| Option              | Web app         | CLI flag          | API field       | Default                       | Range                               | What it does                                                                                                                                                                                                                               |
| ------------------- | --------------- | ----------------- | --------------- | ----------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Offset**          | Offset (area ×) | `--offset`        | `offset`        | 1                             | 1 – 2                               | Enlarges the outline by pushing each control point outward, perpendicular to the curve. **1** = the curve fitted tightly to the head. **2** = the curve encloses twice that area. More of the original photo around the head is then kept. |
| **Control points**  | Control points  | `--points`        | `points`        | all (24–64, set by head size) | 6 – all in the web app (API: 3–200) | How many points the curve passes through. Applied after the offset. Fewer points give a smoother, flowier, more oval curve. All points follow the head's shape closely. Reducing points can change the area by a few percent.              |
| **Outline width**   | Outline width   | `--outline-width` | `outline_width` | 8 px                          | 0 – 30 (API: 0–60)                  | Thickness of the white line around the head. The line is centred on the curve. 0 hides it.                                                                                                                                                 |
| **Outline colour**  | —               | —                 | `outline_color` | `#ffffff`                     | any `#rrggbb`                       | Colour of the head outline.                                                                                                                                                                                                                |
| **Head crop scale** | Head crop scale | `--head-scale`    | `head_scale`    | 2.2                           | 1.6 – 3.2 (API: 1.2–4)              | How large an area around the face is searched for hair. Increase it for long or voluminous hair that gets cut off. Decrease it if parts of other people get included.                                                                      |

### Triangles

| Option           | Web app                | CLI flag            | API field         | Default   | Range                      | What it does                                                                                                                                                                                           |
| ---------------- | ---------------------- | ------------------- | ----------------- | --------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Vertices**     | Vertices               | `--n-points`        | `n_points`        | 1500      | 200 – 6000 (API: 50–20000) | Number of triangle corners scattered over the image. More vertices give smaller triangles and more detail.                                                                                             |
| **Size falloff** | Size falloff           | `--falloff`         | `falloff`         | 1.0       | 0 – 2 (API: 0–3)           | How quickly triangles grow with distance from the head. **0** = similar size everywhere. **1** = size grows roughly in proportion to distance. **2** = tiny near the face and very large at the edges. |
| **Line width**   | Line width (Triangles) | `--cell-line-width` | `cell_line_width` | 1 px      | 0 – 5 (API: 0–12)          | Thickness of the lines between triangles. 0 gives a seamless mosaic.                                                                                                                                   |
| **Line colour**  | —                      | —                   | `cell_line_color` | `#ffffff` | any `#rrggbb`              | Colour of the lines between triangles.                                                                                                                                                                 |

Triangles also come out somewhat smaller wherever the photo has strong edges and detail.

### Matching and reproducibility

| Option              | Web app      | CLI flag       | API field    | Default   | What it does                                                                                                                                                                         |
| ------------------- | ------------ | -------------- | ------------ | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Match threshold** | —            | `--threshold`  | `threshold`  | 0.5       | Minimum similarity (0–1) for an automatic match. Photos of the same person usually score above 0.6, different people below 0.4. If no face reaches it, you choose the face yourself. |
| **Face index**      | click a face | `--face-index` | `face_index` | automatic | Uses a specific detected face (numbered as in the debug image or the face picker) instead of the best match.                                                                         |
| **Seed**            | automatic    | `--seed`       | `seed`       | random    | Fixes the random triangle layout. The web app keeps one seed per image pair, so triangles don't jump while you move sliders. Pass the same seed on the CLI to reproduce a result.    |

### Notes

- Large photos are scaled down to at most **2048 px** on the long side before processing, so the result is that size too.
- Phone photos are rotated according to their EXIF orientation.
- On Apple Silicon the face-matching and head-parsing networks run on the GPU (MPS); elsewhere they use the CPU. Face detection (MTCNN) always runs on the CPU. Set `TESS_DEVICE=cpu` (or `cuda`, `mps`) to override.

## Running the tests

```bash
cd backend
uv run pytest
```

The tests use a public-domain NASA portrait bundled with scikit-image. To also test with your own photos, put pairs in `backend/tests/fixtures/<any-name>/scene.jpg` and `face.jpg`. That folder is gitignored, so your photos stay private.

## Project layout

```
backend/
  app/main.py            FastAPI server (API + serves the frontend)
  app/cli.py             command-line interface
  app/pipeline/          detect → match → parse → spline → triangles → composite
  app/models/bisenet.py  BiSeNet face-parsing network
  tests/
frontend/                plain HTML/CSS/JS, no build step
```

## Third-party models

The pretrained weights come from other projects: [facenet-pytorch](https://github.com/timesler/facenet-pytorch) (MTCNN and FaceNet, trained on VGGFace2) and [face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch) (BiSeNet, trained on CelebAMask-HQ). The datasets behind these weights have their own terms. Check them before any commercial use.

## License

The code in this repository is released under the [MIT License](LICENSE). This covers the code only, not the pretrained model weights described above.
