"""Identify which face in the scene belongs to the person in the reference photo.

InceptionResnetV1 (FaceNet, pretrained on VGGFace2) maps each face crop to a
512-d unit vector; photos of the same person land close together, so cosine
similarity picks the match without any per-person training.
"""

from dataclasses import dataclass

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

from .detect import Face, FaceDetector

# Same person usually scores > 0.6 and different people < 0.4 with this model.
DEFAULT_THRESHOLD = 0.5


class NoFaceError(ValueError):
    pass


@dataclass
class Candidate:
    face: Face
    score: float


@dataclass
class MatchResult:
    candidates: list[Candidate]  # every scene face, in detection order
    best_index: int | None       # index into candidates, None if below threshold


class FaceMatcher:
    def __init__(self, detector: FaceDetector, device: str = "cpu"):
        self.detector = detector
        self.device = torch.device(device)
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    @torch.inference_mode()
    def embed(self, crops: torch.Tensor) -> np.ndarray:
        emb = self.net(crops.to(self.device))
        return torch.nn.functional.normalize(emb, dim=1).cpu().numpy()

    def match(self, scene: np.ndarray, reference: np.ndarray,
              threshold: float = DEFAULT_THRESHOLD) -> MatchResult:
        ref_faces, ref_crops = self.detector.detect(reference)
        if not ref_faces:
            raise NoFaceError("No face found in the face photo.")
        scene_faces, scene_crops = self.detector.detect(scene)
        if not scene_faces:
            raise NoFaceError("No faces found in the scene photo.")

        ref_emb = self.embed(ref_crops[:1])  # most confident face in the reference
        scores = self.embed(scene_crops) @ ref_emb[0]
        candidates = [Candidate(f, float(s)) for f, s in zip(scene_faces, scores)]
        best = int(np.argmax(scores))
        return MatchResult(candidates, best if scores[best] >= threshold else None)
