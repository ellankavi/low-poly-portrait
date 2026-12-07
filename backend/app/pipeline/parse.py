"""Head (face + hair) mask from a face box, using BiSeNet face parsing."""

from pathlib import Path

import cv2
import numpy as np
import torch

from ..models.bisenet import LABELS, BiSeNet

WEIGHTS_URL = "https://huggingface.co/vivym/face-parsing-bisenet/resolve/main/79999_iter.pth"
WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "weights" / "79999_iter.pth"

HEAD_CLASSES = ["skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear", "r_ear",
                "ear_r", "nose", "mouth", "u_lip", "l_lip", "hair"]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 512


def _ensure_weights() -> Path:
    if not WEIGHTS_PATH.exists():
        WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(WEIGHTS_PATH))
    return WEIGHTS_PATH


def head_crop_box(face_box, scale: float, img_shape) -> tuple[int, int, int]:
    """Square crop (x0, y0, side) around a face box, shifted up to include hair.

    The crop may extend beyond the image; the caller pads.
    """
    x1, y1, x2, y2 = face_box
    side = int(round(max(x2 - x1, y2 - y1) * scale))
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2 - 0.12 * side
    return int(round(cx - side / 2)), int(round(cy - side / 2)), max(side, 8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    flood = np.pad(m, 1)
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return mask | holes


class HeadParser:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.net = BiSeNet(n_classes=len(LABELS))
        state = torch.load(_ensure_weights(), map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net.eval().to(self.device)
        self.head_ids = [LABELS.index(c) for c in HEAD_CLASSES]

    @torch.inference_mode()
    def parse(self, crop: np.ndarray) -> np.ndarray:
        """Per-pixel class ids (H, W) for an RGB uint8 crop."""
        h, w = crop.shape[:2]
        x = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        x = (x.astype(np.float32) / 255 - _MEAN) / _STD
        t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(self.device)
        labels = self.net(t).argmax(1)[0].cpu().numpy().astype(np.uint8)
        return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)

    def head_mask(self, img: np.ndarray, face_box, scale: float = 2.2) -> np.ndarray:
        """Bool (H, W) mask of the head containing face_box."""
        H, W = img.shape[:2]
        x0, y0, side = head_crop_box(face_box, scale, img.shape)
        # Pad so the square crop is always fully inside the array.
        pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else img
        crop = padded[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side]

        labels = self.parse(crop)
        head = np.isin(labels, self.head_ids).astype(np.uint8)

        k = max(3, side // 60) | 1
        head = cv2.morphologyEx(head, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        # Keep only the component containing the matched face (other people's
        # heads may also be inside the crop).
        n, comp = cv2.connectedComponents(head)
        if n > 1:
            fx1, fy1, fx2, fy2 = (np.array(face_box) - [x0, y0, x0, y0]).round().astype(int)
            fx1, fy1 = max(fx1, 0), max(fy1, 0)
            region = comp[fy1:max(fy2, fy1 + 1), fx1:max(fx2, fx1 + 1)]
            ids, counts = np.unique(region[region > 0], return_counts=True)
            if len(ids):
                head = (comp == ids[np.argmax(counts)]).astype(np.uint8)
        head = _fill_holes(head.astype(bool))

        full = np.zeros((H + 2 * pad, W + 2 * pad), dtype=bool)
        full[y0 + pad:y0 + pad + side, x0 + pad:x0 + pad + side] = head
        return full[pad:pad + H, pad:pad + W]
