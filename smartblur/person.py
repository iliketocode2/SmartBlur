"""Per-frame person matte (MediaPipe Selfie Segmenter, landscape model)."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODELS = Path(__file__).resolve().parent.parent / "models"


class MediaPipePersonMatte:
    def __init__(self, model_path: Path = MODELS / "selfie_segmenter_landscape.tflite") -> None:
        self._seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
        ))

    def process(self, image: mp.Image, timestamp_ms: int) -> np.ndarray:
        """Return a float32 alpha in [0, 1] at the input image's resolution."""
        result = self._seg.segment_for_video(image, timestamp_ms)
        return result.confidence_masks[0].numpy_view()[..., 0].astype(np.float32)

    def close(self) -> None:
        self._seg.close()
