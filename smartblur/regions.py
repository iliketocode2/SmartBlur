"""Class-agnostic pointing targets for things no detector can name.

RF-DETR knows 80 COCO classes. People also point at signs, posters, whiteboard writing,
fire alarms and door handles. An open-vocabulary detector (YOLO-World via `inference`) was
tried on a recorded pointing clip: about 790 ms per frame on this laptop's CPU, and it still
missed the sign, the fire alarm and the door handle.

Things people point at stand out from the surface behind them, so this module proposes
regions straight from image structure: Canny edges outside the person, grouped by dilation
into blobs (a paragraph of handwriting becomes one blob). Long thin structure lines (door
frames, wall corners) and huge regions are dropped. Each blob's box is filled and used as
its mask, so a whole sign goes sharp, not just its strokes.

Proposals only run while someone is pointing (about 3 ms at 640x360). A small IoU tracker
gives them stable ids, so the focus state machine can dwell on them like any detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

REGION_ID_BASE = 1_000_000   # keeps region ids apart from ByteTrack ids


@dataclass
class Region:
    track_id: int
    box: np.ndarray          # xyxy, work resolution
    missed: int = 0


def propose(work_bgr: np.ndarray, person_alpha: np.ndarray, canny=(30, 90), group_px: int = 10,
            min_area: int = 60, max_frac: float = 0.2, person_pad: int = 15) -> np.ndarray:
    """Return candidate region boxes (N, 4) xyxy in work-resolution pixels."""
    gray = cv2.GaussianBlur(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, *canny)
    person = cv2.dilate((person_alpha > 0.3).astype(np.uint8), np.ones((person_pad, person_pad), np.uint8))
    edges[person > 0] = 0
    grouped = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * group_px + 1,) * 2))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    h, w = gray.shape
    boxes = []
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if area < min_area or bw * bh > max_frac * w * h:
            continue
        if max(bw, bh) > 0.5 * max(w, h) and area / float(bw * bh) < 0.2:
            continue   # long thin structure line: door frame, wall corner, shelf edge
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            if area / float(bw * bh) < 0.2:
                continue   # sparse edge clutter running off the frame
        # undo the grouping dilation so the box hugs the content
        boxes.append([x + group_px, y + group_px, x + bw - group_px, y + bh - group_px])
    out = np.array(boxes, np.float32).reshape(-1, 4)
    keep = (out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])
    return out[keep]


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between box sets a (N,4) and b (M,4)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


@dataclass
class RegionTracker:
    """Greedy IoU tracker. Static background regions keep their id across edge flicker."""

    match_iou: float = 0.3
    max_missed: int = 15
    regions: list[Region] = field(default_factory=list)
    _next_id: int = REGION_ID_BASE

    def update(self, boxes: np.ndarray) -> list[Region]:
        prev = np.array([r.box for r in self.regions], np.float32).reshape(-1, 4)
        m = iou(prev, boxes)
        used_prev, used_new = set(), set()
        for flat in np.argsort(-m, axis=None):
            i, j = divmod(int(flat), m.shape[1]) if m.size else (0, 0)
            if not m.size or m[i, j] < self.match_iou:
                break
            if i in used_prev or j in used_new:
                continue
            self.regions[i].box, self.regions[i].missed = boxes[j], 0
            used_prev.add(i)
            used_new.add(j)
        for i, r in enumerate(self.regions):
            if i not in used_prev:
                r.missed += 1
        self.regions = [r for r in self.regions if r.missed <= self.max_missed]
        for j, b in enumerate(boxes):
            if j not in used_new:
                self.regions.append(Region(self._next_id, b))
                self._next_id += 1
        return [r for r in self.regions if r.missed == 0]

    def get(self, track_id: int) -> Region | None:
        return next((r for r in self.regions if r.track_id == track_id), None)


def box_mask(box: np.ndarray, shape: tuple[int, int], pad: int = 6) -> np.ndarray:
    """Filled (padded) box as a boolean mask: the whole sign/poster, not just its edges."""
    h, w = shape
    x1, y1, x2, y2 = np.round(box).astype(int)
    m = np.zeros((h, w), bool)
    m[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)] = True
    return m


def drop_overlapping(regions: list[Region], det_boxes: np.ndarray | None, max_iou: float = 0.3) -> list[Region]:
    """Detected objects win: drop region proposals that duplicate a detection."""
    if det_boxes is None or not len(det_boxes) or not regions:
        return regions
    m = iou(np.array([r.box for r in regions], np.float32), det_boxes.astype(np.float32))
    return [r for r, row in zip(regions, m) if row.max() < max_iou]
