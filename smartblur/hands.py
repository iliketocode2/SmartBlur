"""Per-frame hand landmarks (MediaPipe Hand Landmarker, 21 keypoints per hand)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODELS = Path(__file__).resolve().parent.parent / "models"

# MediaPipe landmark indices
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
INDEX_MCP, INDEX_PIP = 5, 6

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass
class Hand:
    points: np.ndarray   # (21, 2) float32 pixel coords in the image the tracker was given
    handedness: str      # "Left" / "Right" as MediaPipe reports it
    score: float


class MediaPipeHandTracker:
    def __init__(self, num_hands: int = 2, detection: float = 0.5, presence: float = 0.5, tracking: float = 0.5,
                 model_path: Path = MODELS / "hand_landmarker.task") -> None:
        self._lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=detection,
            min_hand_presence_confidence=presence,
            min_tracking_confidence=tracking,
        ))

    def process(self, image: mp.Image, timestamp_ms: int) -> list[Hand]:
        result = self._lm.detect_for_video(image, timestamp_ms)
        w, h = image.width, image.height
        hands = []
        for lms, cats in zip(result.hand_landmarks, result.handedness):
            pts = np.array([(p.x * w, p.y * h) for p in lms], dtype=np.float32)
            hands.append(Hand(points=pts, handedness=cats[0].category_name, score=cats[0].score))
        return hands

    def close(self) -> None:
        self._lm.close()
