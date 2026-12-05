"""Per-frame person matte (MediaPipe Selfie Segmenter, landscape model)."""

from __future__ import annotations

from pathlib import Path

import cv2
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


def primary_person(
    alpha: np.ndarray,
    keep_points: np.ndarray | None = None,
    other_person_boxes: np.ndarray | None = None,
    threshold: float = 0.5,
    feather_px: int = 4,
) -> np.ndarray:
    """Remove passers-by from the person matte without ever cutting off the user's own hand.

    The matte from MediaPipe keeps *everyone* sharp. A region other than the user's (the
    largest one) is dropped only on positive identification: its centroid lies inside a
    confident detection of a *different* person, and it contains none of `keep_points`
    (the user's hand landmarks).

    Geometric rules ("floating mid-frame") were tried and rejected: on a test clip they
    removed the user's own hand whenever MediaPipe missed it.
    """
    if other_person_boxes is None or not len(other_person_boxes):
        return alpha
    binary = (alpha > threshold).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 2:   # background + at most one person region: nothing to remove
        return alpha
    h, w = labels.shape
    primary = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    with_points: set[int] = set()
    if keep_points is not None and len(keep_points):
        pts = np.clip(np.round(keep_points).astype(int), 0, [w - 1, h - 1])
        with_points = {int(v) for v in labels[pts[:, 1], pts[:, 0]] if v > 0}

    drop = []
    for k in range(1, n):
        if k == primary or k in with_points:
            continue
        cx, cy = centroids[k]
        if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in other_person_boxes):
            drop.append(k)
    if not drop:
        return alpha
    mask = (~np.isin(labels, drop)).astype(np.uint8)
    if feather_px > 0:   # erode the keep-mask so the dropped region's soft fringe goes too
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * feather_px + 1,) * 2))
    return alpha * mask


def other_person_boxes(
    boxes: np.ndarray,
    class_names,
    confidences: np.ndarray,
    alpha: np.ndarray,
    hand_points: np.ndarray | None = None,
    min_confidence: float = 0.6,
    min_height_frac: float = 0.25,
    max_primary_overlap: float = 0.2,
    threshold: float = 0.5,
) -> np.ndarray:
    """Confident, full-size person detections that are NOT the user.

    Rejects boxes the user's (largest) matte region covers >= `max_primary_overlap` of, boxes
    shorter than `min_height_frac` of the frame or below `min_confidence` (a cropped hand at
    the frame edge is sometimes detected as a small, low-confidence "person"), and boxes
    containing the user's hand landmarks.
    """
    out = []
    binary = (alpha > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 2:
        return np.zeros((0, 4), np.float32)
    primary = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    h, w = primary.shape
    for b, name, conf in zip(boxes, class_names, confidences):
        if name != "person" or conf < min_confidence or (b[3] - b[1]) < min_height_frac * h:
            continue
        if hand_points is not None and len(hand_points) and np.any(
                (hand_points[:, 0] >= b[0]) & (hand_points[:, 0] <= b[2])
                & (hand_points[:, 1] >= b[1]) & (hand_points[:, 1] <= b[3])):
            continue
        x1, y1, x2, y2 = np.clip(b.astype(int), 0, [w - 1, h - 1, w - 1, h - 1])
        region = primary[y1:y2 + 1, x1:x2 + 1]
        if region.size and region.mean() < max_primary_overlap:
            out.append(b)
    return np.array(out, np.float32).reshape(-1, 4)
