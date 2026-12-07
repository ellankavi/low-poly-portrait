"""Run the pipeline on two files without the web server.

    uv run python -m app.cli SCENE FACE -o out.png [--n-points 1500] [--debug]

--debug also writes out.debug.png: scene with every detected face (score),
the head mask tinted and the Bezier outline with its control points.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .pipeline import Pipeline, load_image
from .pipeline.spline import sample_bezier


def debug_overlay(scene, result) -> np.ndarray:
    img = scene.copy()
    if result.keep_mask is not None:
        img[result.keep_mask] = (0.6 * img[result.keep_mask] + 0.4 * np.array([0, 160, 255])).astype(np.uint8)
    for i, c in enumerate(result.match.candidates):
        x1, y1, x2, y2 = map(int, c.face.box)
        color = (0, 220, 0) if i == result.face_index else (220, 0, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"#{i} {c.score:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if result.bezier is not None:
        cv2.polylines(img, [sample_bezier(result.bezier).round().astype(np.int32)], True, (255, 255, 0), 2)
        for seg in result.bezier:
            cv2.circle(img, tuple(seg[0].round().astype(int)), 4, (255, 0, 255), -1)
            for c in seg[1:3]:
                cv2.circle(img, tuple(c.round().astype(int)), 2, (255, 255, 255), -1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("face", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out.png"))
    ap.add_argument("--offset", type=float, default=1.0, help="outline area factor, 1..2")
    ap.add_argument("--points", type=int, help="on-curve points after offset (fewer = flowier)")
    ap.add_argument("--n-points", type=int, default=1500, help="triangle vertices")
    ap.add_argument("--falloff", type=float, default=1.0, help="triangle growth with distance from face")
    ap.add_argument("--outline-width", type=int, default=8)
    ap.add_argument("--cell-line-width", type=int, default=1)
    ap.add_argument("--head-scale", type=float, default=2.2)
    ap.add_argument("--face-index", type=int)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    scene = load_image(args.scene.read_bytes())
    face = load_image(args.face.read_bytes())
    result = Pipeline().process(scene, face, face_index=args.face_index, threshold=args.threshold,
                                head_scale=args.head_scale, offset=args.offset, points=args.points,
                                n_points=args.n_points, falloff=args.falloff,
                                outline_width=args.outline_width,
                                cell_line_width=args.cell_line_width, seed=args.seed)

    for i, c in enumerate(result.match.candidates):
        mark = "  <- used" if i == result.face_index else ""
        print(f"face #{i}: score {c.score:.3f}, box {[round(v) for v in c.face.box]}{mark}")
    if result.image is None:
        print("No confident match; rerun with --face-index N.")
    else:
        Image.fromarray(result.image).save(args.out)
        print(f"outline: {len(result.bezier)} points (base {result.base_points}), "
              f"area x{result.offset_area_ratio:.3f} after offset, x{result.final_area_ratio:.3f} final")
        print(f"wrote {args.out}")
    if args.debug:
        dbg = args.out.with_suffix(".debug.png")
        Image.fromarray(debug_overlay(scene, result)).save(dbg)
        print(f"wrote {dbg}")


if __name__ == "__main__":
    main()
