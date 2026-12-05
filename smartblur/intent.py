"""Pure intent logic: which detected object (if any) is the user showing?

No I/O, no models. Everything takes numpy arrays in work-resolution pixel coords, so
it is unit-testable with synthetic keypoints and boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .hands import FINGERTIPS


@dataclass(frozen=True)
class Candidate:
    index: int          # row in the detections array
    track_id: int
    score: float
    reason: str         # "held" (later: "pointed")


def expand_box(box: np.ndarray, frac: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    dw, dh = (x2 - x1) * frac / 2, (y2 - y1) * frac / 2
    return np.array([x1 - dw, y1 - dh, x2 + dw, y2 + dh], dtype=np.float32)


def held_score(hand_points: np.ndarray, box: np.ndarray, expand: float = 0.15) -> float:
    """Fraction of the 5 fingertips that fall inside the (expanded) object box."""
    x1, y1, x2, y2 = expand_box(box, expand)
    tips = hand_points[list(FINGERTIPS)]
    inside = (tips[:, 0] >= x1) & (tips[:, 0] <= x2) & (tips[:, 1] >= y1) & (tips[:, 1] <= y2)
    return float(inside.mean())


def select_held(
    hands: Sequence[np.ndarray],
    boxes: np.ndarray,
    class_names: Sequence[str],
    track_ids: Sequence[int] | None,
    excluded: Sequence[str] = (),
    expand: float = 0.15,
    min_score: float = 0.4,
) -> Candidate | None:
    """Pick the object most convincingly held by any hand.

    Ties on score go to the smaller box: a hand inside a large object box is weaker
    evidence than a hand gripping a small one.
    """
    if not len(hands) or not len(boxes):
        return None
    excluded_set = set(excluded)
    best: tuple[float, float, int] | None = None   # (score, -area, index)
    for i, box in enumerate(boxes):
        if class_names[i] in excluded_set:
            continue
        score = max(held_score(h, box, expand) for h in hands)
        if score < min_score:
            continue
        area = float((box[2] - box[0]) * (box[3] - box[1]))
        key = (score, -area, i)
        if best is None or key[:2] > best[:2]:
            best = key
    if best is None:
        return None
    i = best[2]
    tid = int(track_ids[i]) if track_ids is not None else -1
    return Candidate(index=i, track_id=tid, score=best[0], reason="held")
