"""Combine the person matte with the focused object's mask, smoothly over time."""

from __future__ import annotations

import cv2
import numpy as np


class MatteComposer:
    def __init__(self, ema: float = 0.6, dilate_px: int = 3, fade_seconds: float = 0.2) -> None:
        self.ema = ema
        self.fade_seconds = fade_seconds
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2) if dilate_px else None
        self.obj_alpha: np.ndarray | None = None
        self.fade = 0.0     # 0 = object blurred, 1 = object fully sharp

    def update(self, person: np.ndarray, obj_mask: np.ndarray | None, locked: bool, dt: float) -> np.ndarray:
        """person: float alpha (H, W). obj_mask: bool (H, W) of the locked object, if detected this frame."""
        if obj_mask is not None and locked:
            m = obj_mask.astype(np.uint8)
            if self.kernel is not None:
                m = cv2.dilate(m, self.kernel)
            new = m.astype(np.float32)
            if self.obj_alpha is None or self.obj_alpha.shape != new.shape or self.fade == 0.0:
                self.obj_alpha = new
            else:
                self.obj_alpha = cv2.addWeighted(new, self.ema, self.obj_alpha, 1.0 - self.ema, 0)

        step = dt / self.fade_seconds if self.fade_seconds > 0 else 1.0
        self.fade = min(1.0, self.fade + step) if locked else max(0.0, self.fade - step)

        if self.obj_alpha is None or self.fade == 0.0:
            return person
        return np.maximum(person, self.obj_alpha * self.fade)
