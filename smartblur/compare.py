"""Side-by-side demo view: today's background blur vs SmartBlur, in one 1280x720 frame.

The output must stay 1280x720 for the virtual camera, so each side is shown at half size
(640x360), centred vertically, with a title above and a one-line caption below.
"""

from __future__ import annotations

import cv2
import numpy as np

BG = (24, 24, 24)
WHITE = (245, 245, 245)
GREY = (170, 170, 170)
GREEN = (83, 168, 52)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _centered_text(img: np.ndarray, text: str, cx: int, y: int, scale: float, color, thickness: int) -> None:
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(img, text, (cx - tw // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)


def side_by_side(baseline: np.ndarray, smart: np.ndarray, caption: str = "",
                 size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    """Compose `baseline` (left) and `smart` (right) into one frame of `size` (w, h)."""
    w, h = size
    half_w = w // 2
    half_h = baseline.shape[0] * half_w // baseline.shape[1]   # keep the camera's aspect ratio
    top = (h - half_h) // 2
    canvas = np.full((h, w, 3), BG, np.uint8)
    canvas[top:top + half_h, :half_w] = cv2.resize(baseline, (half_w, half_h), interpolation=cv2.INTER_AREA)
    canvas[top:top + half_h, half_w:] = cv2.resize(smart, (w - half_w, half_h), interpolation=cv2.INTER_AREA)
    cv2.line(canvas, (half_w, top), (half_w, top + half_h), BG, 4)

    title_y = top - 28
    _centered_text(canvas, "Standard background blur", half_w // 2, title_y, 0.95, GREY, 2)
    _centered_text(canvas, "SmartBlur", half_w + half_w // 2, title_y, 0.95, GREEN, 2)
    if caption:
        _centered_text(canvas, caption, half_w + half_w // 2, top + half_h + 42, 0.7, WHITE, 2)
    _centered_text(canvas, "person only", half_w // 2, top + half_h + 42, 0.7, GREY, 1)
    return canvas


def describe(focus_reason: str | None, label: str | None) -> str:
    """Caption for the SmartBlur side.

    Deliberately avoids COCO class names: on test clips a sharpie was labelled "knife" and a
    phone "remote". The caption names the behaviour, which is what the demo is about.
    """
    if not focus_reason:
        return "person + whatever you show"
    if focus_reason == "pointed":
        return "pointing at writing" if label == "writing" else "pointing at something"
    return "holding something up"
