"""Combine the person matte with the focused object's mask, smoothly over time."""

from __future__ import annotations

import cv2
import numpy as np


class MatteComposer:
    """Sharp region = max(person, focused object's mask), with two smooth fades:

    * `fade` follows the focus lock: it ramps up over `fade_seconds` when focus locks and
      down when it releases.
    * `vis` follows whether the locked object is still *seen*. The lock is deliberately kept
      for up to about a second after the object goes missing, so one dropped detection doesn't
      blur it. Without `vis`, the object's last mask stayed sharp in place for that time: a
      "ghost" patch of background where the object used to be. Now, once the object has been
      unseen for `unseen_hold_s`, its mask fades out over `fade_seconds` even though the lock
      holds, and fades back in if the object reappears.
    """

    def __init__(self, ema: float = 0.6, dilate_px: int = 3, fade_seconds: float = 0.2,
                 unseen_hold_s: float = 0.3) -> None:
        self.ema = ema
        self.fade_seconds = fade_seconds
        self.unseen_hold_s = unseen_hold_s
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2) if dilate_px else None
        self.obj_alpha: np.ndarray | None = None
        self.fade = 0.0     # 0 = object blurred, 1 = object fully sharp (follows the lock)
        self.vis = 1.0      # 0 = object unseen for too long, 1 = seen recently
        self.unseen = 0.0   # seconds since the locked object's mask was last given
        self._key: object = None   # which lock obj_alpha belongs to

    @property
    def object_weight(self) -> float:
        """How sharp the focused object currently is, 0..1 (for logs and tests)."""
        return 0.0 if self.obj_alpha is None else self.fade * self.vis

    @property
    def last_mask(self) -> np.ndarray | None:
        """Where the focused object was last drawn (bool), to recognise it under a new track id."""
        return None if self.obj_alpha is None else self.obj_alpha > 0.5

    def update(self, person: np.ndarray, obj_mask: np.ndarray | None, locked: bool, dt: float,
               key: object = None) -> np.ndarray:
        """person: float alpha (H, W). obj_mask: bool (H, W) of the locked object, if detected this frame.
        key: the locked target's id. A different key means a different object, so the previous
        object's mask is dropped rather than drawn (or matched) in the new object's place."""
        if locked and (key != self._key or self.fade == 0.0):   # a new lock, or a re-lock after release
            # fade is kept on purpose: most lock switches are ByteTrack renaming the same held
            # object (40 times on held_test), and fading in again each time blurred it ~15% of frames
            self._key = key
            self.obj_alpha, self.unseen, self.vis = None, 0.0, 1.0
        step = dt / self.fade_seconds if self.fade_seconds > 0 else 1.0
        if obj_mask is not None and locked:
            m = obj_mask.astype(np.uint8)
            if self.kernel is not None:
                m = cv2.dilate(m, self.kernel)
            new = m.astype(np.float32)
            if self.obj_alpha is None or self.obj_alpha.shape != new.shape or self.fade == 0.0:
                self.obj_alpha = new          # a fresh lock starts from this mask, fully visible
                self.vis = 1.0
            else:
                self.obj_alpha = cv2.addWeighted(new, self.ema, self.obj_alpha, 1.0 - self.ema, 0)
            self.unseen = 0.0
        elif locked:
            self.unseen += dt

        seen = self.unseen <= self.unseen_hold_s
        self.vis = min(1.0, self.vis + step) if seen else max(0.0, self.vis - step)
        self.fade = min(1.0, self.fade + step) if locked else max(0.0, self.fade - step)
        if not locked and self.fade == 0.0:
            self.unseen, self.vis = 0.0, 1.0

        weight = self.object_weight
        if weight == 0.0:
            return person
        return np.maximum(person, self.obj_alpha * weight)


def find_stand_in(last: np.ndarray | None, masks: np.ndarray | None, class_names, excluded=(),
                  min_iou: float = 0.3, allowed=None) -> int | None:
    """Index of the detection that is most likely the locked object under a new track id.

    ByteTrack sometimes gives a held object a new id (often with a new class name too) while
    it never left the frame. On the held-object test clip, two thirds of the frames where the
    locked id was missing still had the object detected under another id. A detection whose
    mask overlaps the locked object's last mask by `min_iou` or more stands in for it. If none
    does, the object really is gone. `last` is that last mask (bool, H x W). If `allowed` is
    given, only those detection indices are considered (the caller passes the ones still held).
    """
    if last is None or masks is None or not len(masks) or not last.any():
        return None
    best, best_iou = None, min_iou
    for i, m in enumerate(masks):
        if class_names[i] in excluded or (allowed is not None and i not in allowed):
            continue
        inter = np.count_nonzero(m & last)
        if not inter:
            continue
        iou = inter / np.count_nonzero(m | last)
        if iou >= best_iou:
            best, best_iou = i, iou
    return best

