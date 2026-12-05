"""Pure intent logic: which detected object (if any) is the user showing?

No I/O and no models. Everything takes numpy arrays in work-resolution pixel coords, so
it is unit-testable with synthetic keypoints, boxes and masks.

Evidence for "held", per object:
  hand    : hand landmarks fall on the object's (expanded) box. This is the strongest cue,
            but it needs MediaPipe to find the hand, which fails when the hand is cut off by
            the frame edge or wrapped around the object.
  contact : the object's mask overlaps the person's silhouette (the arm or torso it's held against).
  edge    : the object touches the left, right or bottom frame edge. Its holder is out of view:
            the hand is cropped by the frame, so neither MediaPipe nor the person matte sees it.
  motion  : the object moved recently. Desk objects in front of you and shelf objects at the
            frame edge are anchored but don't move.

"Anchored" means contact or edge. Acquiring focus needs `hand`, or anchored plus `motion`.
Keeping focus needs `hand` or anchored.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .hands import FINGERTIPS


@dataclass(frozen=True)
class Candidate:
    index: int          # row in the detections array
    track_id: int
    score: float
    reason: str         # "hand" | "contact+motion" | "contact" (later: "pointed")


@dataclass(frozen=True)
class ObjectEvidence:
    index: int
    track_id: int
    class_name: str
    fingertips: float   # fraction of fingertips on the expanded box (best hand)
    landmarks: int      # number of hand landmarks on the expanded box (best hand)
    contact: float      # fraction of the object mask overlapping the dilated person silhouette
    motion: float       # recent box-centre travel, as a fraction of the frame diagonal
    edge: bool = False  # box touches the left/right/bottom frame border

    def hand_cue(self, min_fingertips: float, min_landmarks: int) -> bool:
        return self.fingertips >= min_fingertips or self.landmarks >= min_landmarks


def expand_box(box: np.ndarray, frac: float, min_px: float = 0.0) -> np.ndarray:
    """Grow a box by `frac` of its size per axis, but by at least `min_px` on every side.

    The floor matters for thin objects (pens, markers, cables): 15% of a 6 px wide box
    is under 1 px, so fingers wrapped around the object would land outside it.
    """
    x1, y1, x2, y2 = box
    dw = max((x2 - x1) * frac / 2, min_px)
    dh = max((y2 - y1) * frac / 2, min_px)
    return np.array([x1 - dw, y1 - dh, x2 + dw, y2 + dh], dtype=np.float32)


def _inside(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return (points[:, 0] >= x1) & (points[:, 0] <= x2) & (points[:, 1] >= y1) & (points[:, 1] <= y2)


def held_score(hand_points: np.ndarray, box: np.ndarray, expand: float = 0.15, min_px: float = 0.0) -> float:
    """Fraction of the 5 fingertips that fall inside the (expanded) object box."""
    return float(_inside(hand_points[list(FINGERTIPS)], expand_box(box, expand, min_px)).mean())


def landmarks_on_box(hand_points: np.ndarray, box: np.ndarray, expand: float = 0.15, min_px: float = 0.0) -> int:
    """How many of the 21 hand landmarks fall inside the (expanded) object box."""
    return int(_inside(hand_points, expand_box(box, expand, min_px)).sum())


def dilate_person(person_alpha: np.ndarray, px: int, threshold: float = 0.5) -> np.ndarray:
    """Binary person silhouette, grown by `px` so objects held against it count as touching."""
    sil = (person_alpha > threshold).astype(np.uint8)
    if px > 0:
        sil = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
    return sil.astype(bool)


def contact_fraction(obj_mask: np.ndarray | None, box: np.ndarray, person_dilated: np.ndarray) -> float:
    """Fraction of the object's pixels (mask, or box if no mask) that overlap the person silhouette."""
    if obj_mask is not None and obj_mask.any():
        return float(person_dilated[obj_mask].mean())
    h, w = person_dilated.shape
    x1, y1, x2, y2 = np.clip(box.astype(int), 0, [w - 1, h - 1, w - 1, h - 1])
    region = person_dilated[y1:y2 + 1, x1:x2 + 1]
    return float(region.mean()) if region.size else 0.0


def touches_edge(box: np.ndarray, width: int, height: int, margin: float) -> bool:
    """Box within `margin` px of the left, right or bottom border (not the top: ceilings and shelves)."""
    x1, _, x2, y2 = box
    return bool(x1 <= margin or x2 >= width - 1 - margin or y2 >= height - 1 - margin)


class MotionHistory:
    """Remembers recent box centres per track id; reports how far each object travelled."""

    def __init__(self, window: int = 10, diag: float = 734.0) -> None:
        self.window = window
        self.diag = diag
        self._hist: dict[int, deque[np.ndarray]] = {}

    def update(self, track_ids: Sequence[int], boxes: np.ndarray) -> None:
        seen = set()
        for tid, b in zip(track_ids, boxes):
            tid = int(tid)
            seen.add(tid)
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], dtype=np.float32)
            self._hist.setdefault(tid, deque(maxlen=self.window)).append(c)
        for tid in [t for t in self._hist if t not in seen and len(self._hist) > 64]:
            del self._hist[tid]

    def motion(self, track_id: int) -> float:
        h = self._hist.get(int(track_id))
        if not h or len(h) < 2:
            return 0.0
        pts = np.stack(h)
        span = pts.max(axis=0) - pts.min(axis=0)
        return float(np.hypot(*span) / self.diag)


def gather_evidence(
    hands: Sequence[np.ndarray],
    boxes: np.ndarray,
    class_names: Sequence[str],
    track_ids: Sequence[int] | None,
    masks: np.ndarray | None = None,
    person_dilated: np.ndarray | None = None,
    motion: MotionHistory | None = None,
    excluded: Sequence[str] = (),
    expand: float = 0.15,
    min_px: float = 0.0,
    frame_size: tuple[int, int] | None = None,
    edge_margin: float = 0.0,
) -> list[ObjectEvidence]:
    out = []
    excluded_set = set(excluded)
    for i, box in enumerate(boxes):
        if class_names[i] in excluded_set:
            continue
        tid = int(track_ids[i]) if track_ids is not None else -1
        tips = max((held_score(h, box, expand, min_px) for h in hands), default=0.0)
        lms = max((landmarks_on_box(h, box, expand, min_px) for h in hands), default=0)
        contact = 0.0
        if person_dilated is not None:
            contact = contact_fraction(masks[i] if masks is not None else None, box, person_dilated)
        mot = motion.motion(tid) if motion is not None and tid >= 0 else 0.0
        edge = touches_edge(box, *frame_size, edge_margin) if frame_size is not None and edge_margin > 0 else False
        out.append(ObjectEvidence(i, tid, str(class_names[i]), tips, lms, contact, mot, edge))
    return out


def choose(
    evidence: Sequence[ObjectEvidence],
    locked_id: int | None,
    boxes: np.ndarray,
    min_fingertips: float = 0.4,
    min_landmarks: int = 4,
    min_contact: float = 0.3,
    min_motion: float = 0.02,
) -> Candidate | None:
    """Pick the object the user is showing this frame.

    The currently locked object keeps focus on weaker evidence (hand or contact), which
    is hysteresis on the cue itself. A new object needs a hand cue, or contact plus motion.
    Hand evidence beats contact; within a tier the locked object wins, then the higher
    score, then the smaller box.
    """
    best: tuple[tuple, Candidate] | None = None
    for ev in evidence:
        if ev.track_id < 0 and locked_id is not None:   # untracked detections can't hold a lock
            continue
        hand = ev.hand_cue(min_fingertips, min_landmarks)
        anchor = "contact" if ev.contact >= min_contact else ("edge" if ev.edge else None)
        if hand:
            rank, reason, score = 2, "hand", max(ev.fingertips, ev.landmarks / 21)
        elif anchor and ev.motion >= min_motion:
            rank, reason, score = 1, f"{anchor}+motion", max(ev.contact, 0.5 * ev.edge)
        elif anchor and ev.track_id == locked_id:
            rank, reason, score = 1, anchor, max(ev.contact, 0.5 * ev.edge)
        else:
            continue
        b = boxes[ev.index]
        area = float((b[2] - b[0]) * (b[3] - b[1]))
        key = (rank, ev.track_id == locked_id, score, -area)
        cand = Candidate(ev.index, ev.track_id, score, reason)
        if best is None or key > best[0]:
            best = (key, cand)
    return best[1] if best else None


def select_held(
    hands: Sequence[np.ndarray],
    boxes: np.ndarray,
    class_names: Sequence[str],
    track_ids: Sequence[int] | None,
    excluded: Sequence[str] = (),
    expand: float = 0.15,
    min_score: float = 0.4,
    min_px: float = 0.0,
) -> Candidate | None:
    """Hand-only selection (fingertips on the box). Kept for tests and simple callers."""
    if not len(hands) or not len(boxes):
        return None
    ev = gather_evidence(hands, boxes, class_names, track_ids, excluded=excluded, expand=expand, min_px=min_px)
    return choose(ev, None, boxes, min_fingertips=min_score, min_landmarks=99, min_contact=2.0)


# --- pointing ------------------------------------------------------------------------

WRIST_I, INDEX_MCP_I, INDEX_PIP_I, INDEX_TIP_I = 0, 5, 6, 8
MIDDLE_MCP_I = 9
PINKY_MCP_I, PINKY_PIP_I, PINKY_TIP_I = 17, 18, 20
CURL_FINGERS = ((10, 12), (14, 16))   # (PIP, TIP) of middle and ring


@dataclass(frozen=True)
class PointingRay:
    origin: np.ndarray      # index fingertip (x, y)
    direction: np.ndarray   # unit vector, knuckle -> fingertip
    length_ratio: float     # |knuckle->tip| / hand size; small = pointing toward the camera

    @property
    def foreshortened(self) -> bool:
        return self.length_ratio < 0.5


def pointing_ray(points: np.ndarray, curl_ratio: float = 1.1, extend_ratio: float = 1.0) -> PointingRay | None:
    """Return the pointing ray if this hand is pointing, else None.

    Pointing = index extended (tip farther from the wrist than its PIP joint) while the
    middle and ring fingers are curled (tip no farther from the wrist than `curl_ratio` x
    their PIP). The thumb is ignored; people point both ways.

    Fallback: for a small hand seen from behind, MediaPipe sometimes swaps the finger
    order and reports the *pinky* extended and the index curled (seen on a recorded clip,
    arm stretched toward a wall sign). If the index isn't extended but the pinky is, and
    the middle and ring are curled, the pinky gives the ray.
    """
    wrist = points[WRIST_I]
    hand_size = float(np.linalg.norm(points[MIDDLE_MCP_I] - wrist))
    if hand_size < 1e-3:
        return None

    def d(i: int) -> float:
        return float(np.linalg.norm(points[i] - wrist))

    if any(d(tip) > curl_ratio * d(pip) for pip, tip in CURL_FINGERS):
        return None
    if d(INDEX_TIP_I) >= extend_ratio * d(INDEX_PIP_I) * 1.0001:
        mcp, tip = INDEX_MCP_I, INDEX_TIP_I
    elif d(PINKY_TIP_I) >= 1.15 * d(PINKY_PIP_I) and d(INDEX_TIP_I) < d(INDEX_PIP_I):
        mcp, tip = PINKY_MCP_I, PINKY_TIP_I
    else:
        return None
    vec = points[tip] - points[mcp]
    length = float(np.linalg.norm(vec))
    if length < 1e-3:
        return None
    return PointingRay(points[tip].astype(np.float32), (vec / length).astype(np.float32), length / hand_size)


def ray_hits_box(origin: np.ndarray, direction: np.ndarray, box: np.ndarray) -> float | None:
    """Distance along the ray to the box (slab test), or None if it misses / box is behind."""
    t_near, t_far = -np.inf, np.inf
    for axis in (0, 1):
        lo, hi = box[axis], box[axis + 2]
        o, v = origin[axis], direction[axis]
        if abs(v) < 1e-9:
            if not lo <= o <= hi:
                return None
            continue
        t1, t2 = (lo - o) / v, (hi - o) / v
        t_near, t_far = max(t_near, min(t1, t2)), min(t_far, max(t1, t2))
    if t_near > t_far or t_far < 0:
        return None
    return float(max(t_near, 0.0))


def box_distance(point: np.ndarray, box: np.ndarray) -> float:
    dx = max(box[0] - point[0], 0.0, point[0] - box[2])
    dy = max(box[1] - point[1], 0.0, point[1] - box[3])
    return float(np.hypot(dx, dy))


def select_pointed(
    rays: Sequence[PointingRay],
    hands: Sequence[np.ndarray],
    boxes: np.ndarray,
    class_names: Sequence[str],
    track_ids: Sequence[int] | None,
    excluded: Sequence[str] = ("person",),
    cone_deg: float = 18.0,
    fallback_px: float = 40.0,
    held_landmarks: int = 4,
    expand: float = 0.15,
    min_px: float = 0.0,
    diag: float = 734.0,
    unholdable: Sequence[str] = ("region",),
) -> tuple[Candidate | None, list[dict]]:
    """Pick the object a pointing hand points at.

    Cost per object = angle off the ray (0 if the ray passes through the box) / cone, plus
    a small distance term so the nearest object along the ray wins. Objects that a hand is
    holding are skipped. For a foreshortened ray (pointing at the camera) only objects
    within `fallback_px` of the fingertip qualify.
    Returns (best candidate or None, per-object debug info).
    """
    if not len(rays) or not len(boxes):
        return None, []
    excluded_set = set(excluded)
    cone = np.deg2rad(cone_deg)
    best: tuple[float, Candidate] | None = None
    debug = []
    for i, box in enumerate(boxes):
        if class_names[i] in excluded_set:
            continue
        if class_names[i] not in unholdable and any(
                landmarks_on_box(h, box, expand, min_px) >= held_landmarks for h in hands):
            continue   # being held, not pointed at (walls/whiteboards can't be held: fingertips touch them)
        tid = int(track_ids[i]) if track_ids is not None else -1
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], np.float32)
        for ray in rays:
            if ray.foreshortened:
                dist = box_distance(ray.origin, box)
                if dist > fallback_px:
                    continue
                angle, along = 0.0, dist
            else:
                along = ray_hits_box(ray.origin, ray.direction, box)
                if along is not None:
                    angle = 0.0
                else:
                    v = center - ray.origin
                    norm = float(np.linalg.norm(v))
                    if norm < 1e-3:
                        continue
                    angle = float(np.arccos(np.clip(np.dot(v / norm, ray.direction), -1.0, 1.0)))
                    if angle > cone:
                        continue
                    along = norm
            cost = angle / cone + 0.5 * along / diag
            debug.append({"id": tid, "cls": str(class_names[i]), "angle": round(float(np.rad2deg(angle)), 1),
                          "dist": round(along, 1)})
            cand = Candidate(i, tid, 1.0 - min(cost, 1.0), "pointed")
            if best is None or cost < best[0]:
                best = (cost, cand)
    return (best[1] if best else None), debug


def merge(held: Candidate | None, pointed: Candidate | None, locked_id: int | None) -> Candidate | None:
    """One piece of evidence per frame: whichever supports the current lock, else a hand-held
    object, else the pointed-at object, else contact/edge evidence."""
    options = [c for c in (held, pointed) if c is not None]
    if not options:
        return None
    for c in options:
        if c.track_id == locked_id:
            return c
    if held is not None and held.reason == "hand":
        return held
    return pointed or held
