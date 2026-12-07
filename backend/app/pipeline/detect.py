"""Face detection with MTCNN (facenet-pytorch, pretrained)."""

from dataclasses import dataclass

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image


@dataclass
class Face:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels
    prob: float
    landmarks: np.ndarray  # (5, 2): eyes, nose, mouth corners


class FaceDetector:
    def __init__(self, min_prob: float = 0.9, device: str = "cpu"):
        # MTCNN stays on CPU: its cascade of tiny nets gains nothing from MPS and
        # some of its ops are unreliable there.
        self.mtcnn = MTCNN(image_size=160, margin=20, keep_all=True, post_process=True,
                           device=torch.device(device))
        self.min_prob = min_prob

    def detect(self, img: np.ndarray) -> tuple[list[Face], torch.Tensor | None]:
        """Find faces in an RGB uint8 image.

        Returns the faces (most confident first) and their 160×160 crops as a
        (N, 3, 160, 160) tensor normalised for InceptionResnetV1, or None if no face.
        """
        pil = Image.fromarray(img)
        boxes, probs, points = self.mtcnn.detect(pil, landmarks=True)
        if boxes is None:
            return [], None
        keep = [i for i in np.argsort(-probs) if probs[i] >= self.min_prob]
        if not keep:
            return [], None
        boxes, probs, points = boxes[keep], probs[keep], points[keep]
        crops = self.mtcnn.extract(pil, boxes, save_path=None)
        if crops.ndim == 3:
            crops = crops[None]
        faces = [Face(tuple(float(v) for v in b), float(p), lm) for b, p, lm in zip(boxes, probs, points)]
        return faces, crops
