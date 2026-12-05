"""Debug overlay for the demo: hand skeletons, object boxes coloured by focus state, HUD."""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .focus import FocusSnapshot, State
from .hands import CONNECTIONS, FINGERTIPS, Hand

GREY = sv.Color.from_hex("#9aa0a6")
AMBER = sv.Color.from_hex("#f9ab00")
GREEN = sv.Color.from_hex("#34a853")

_box = sv.BoxAnnotator(thickness=2, color_lookup=sv.ColorLookup.INDEX)
_label = sv.LabelAnnotator(text_scale=0.5, text_thickness=1, text_padding=4, color_lookup=sv.ColorLookup.INDEX)


def _scaled(det: sv.Detections, sx: float, sy: float) -> sv.Detections:
    out = sv.Detections(xyxy=det.xyxy * np.array([sx, sy, sx, sy], dtype=np.float32),
                        confidence=det.confidence, class_id=det.class_id, tracker_id=det.tracker_id)
    out.data = dict(det.data)
    return out


def draw(frame: np.ndarray, hands: list[Hand], det: sv.Detections | None, focus: FocusSnapshot,
         scale: tuple[float, float], hud: list[str], cues: dict | None = None,
         rays: list | None = None, cone_deg: float = 18.0, regions: list | None = None) -> np.ndarray:
    """`cues`: track_id -> intent.ObjectEvidence, shown as h<landmarks> c<contact> m<motion>."""
    sx, sy = scale
    out = frame
    cues = cues or {}

    if det is not None and len(det):
        colors, labels = [], []
        for i in range(len(det)):
            tid = int(det.tracker_id[i]) if det.tracker_id is not None else -1
            name = det.data["class_name"][i]
            ev = cues.get(tid)
            cue = f" h{ev.landmarks} c{ev.contact:.2f} m{ev.motion:.2f}" if ev is not None else ""
            if tid == focus.locked_id:
                colors.append(GREEN)
                labels.append(f"{name} #{tid} SHARP{cue}")
            elif tid == focus.candidate_id:
                colors.append(AMBER)
                labels.append(f"{name} #{tid} {int(focus.progress * 100)}%{cue}")
            else:
                colors.append(GREY)
                labels.append(f"{name} #{tid}{cue}")
        palette = sv.ColorPalette(colors)
        _box.color = palette
        _label.color = palette
        sdet = _scaled(det, sx, sy)
        out = _box.annotate(out, sdet)
        out = _label.annotate(out, sdet, labels=labels)

    for hand in hands:
        pts = (hand.points * np.array([sx, sy], dtype=np.float32)).astype(int)
        for a, b in CONNECTIONS:
            cv2.line(out, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            color = (83, 168, 52) if i in FINGERTIPS else (200, 200, 200)
            cv2.circle(out, tuple(p), 5 if i in FINGERTIPS else 3, color, -1, cv2.LINE_AA)

    for reg in regions or []:   # class-agnostic pointing candidates (signs, writing, ...)
        x1, y1, x2, y2 = (reg.box * np.array([sx, sy, sx, sy], dtype=np.float32)).astype(int)
        locked = reg.track_id == focus.locked_id
        color = (83, 168, 52) if locked else (200, 200, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if locked else 1, cv2.LINE_AA)
        if locked:
            cv2.putText(out, "region SHARP", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        elif reg.track_id == focus.candidate_id:
            cv2.putText(out, f"region {int(focus.progress * 100)}%", (x1, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 171, 249), 1, cv2.LINE_AA)

    for ray in rays or []:
        s = np.array([sx, sy], dtype=np.float32)
        o = ray.origin * s
        if ray.foreshortened:   # pointing at the camera: show the fingertip search radius instead
            cv2.circle(out, tuple(o.astype(int)), int(40 * sx), (0, 171, 249), 2, cv2.LINE_AA)
            continue
        length = 2000.0
        end = (o + ray.direction * length).astype(int)
        cv2.line(out, tuple(o.astype(int)), tuple(end), (0, 171, 249), 2, cv2.LINE_AA)
        for sign in (-1, 1):   # cone edges
            a = np.deg2rad(cone_deg) * sign
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
            e = (o + rot @ ray.direction * length).astype(int)
            cv2.line(out, tuple(o.astype(int)), tuple(e), (0, 171, 249), 1, cv2.LINE_AA)

    state_color = {State.IDLE: (166, 160, 154), State.CANDIDATE: (0, 171, 249), State.LOCKED: (83, 168, 52)}
    y = 30
    cv2.putText(out, f"SmartBlur {focus.state.value}", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                state_color[focus.state], 2, cv2.LINE_AA)
    for line in hud:
        y += 24
        cv2.putText(out, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out
