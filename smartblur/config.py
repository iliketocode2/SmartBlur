"""Every tunable SmartBlur parameter in one place."""

from __future__ import annotations

from dataclasses import dataclass, field

# Classes that should never count as "held up to show": furniture, desk peripherals,
# and the person themselves. Hands resting on a keyboard or table must not trigger focus.
DEFAULT_HELD_EXCLUDED = (
    "person", "chair", "couch", "bed", "dining table", "toilet", "sink", "refrigerator",
    "oven", "microwave", "tv", "laptop", "keyboard", "mouse", "bench", "potted plant",
)


@dataclass
class Config:
    # Resolutions
    frame_w: int = 1280          # camera + virtual camera output
    frame_h: int = 720
    work_w: int = 640            # MediaPipe, RF-DETR, masks and intent all run at this size
    work_h: int = 360
    fps: int = 30

    # Object detector (Roboflow inference)
    model_id: str = "rfdetr-seg-nano"
    device: str = "NPU"          # NPU | GPU | CPU (OpenVINO) | CPU-ORT (stock onnxruntime)
    det_confidence: float = 0.20            # low is OK: an object still needs a hand/contact/edge cue (tuned on held_test)
    tracker_high_conf: float = 0.0       # ByteTrack new-track threshold; 0 = same as det_confidence
    det_max_hz: float = 12.0             # cap detector rate: frees CPU for the per-frame path
    max_object_area_frac: float = 0.35   # ignore boxes covering more of the frame than this
    held_excluded_classes: tuple[str, ...] = field(default=DEFAULT_HELD_EXCLUDED)

    # Hands. 0.3 was tried for partial hands: 4x slower, no extra detections on a test clip.
    num_hands: int = 2
    hand_detection_confidence: float = 0.5
    hand_presence_confidence: float = 0.5
    hand_tracking_confidence: float = 0.5

    # Held-object intent
    held_box_expand: float = 0.15        # grow the object box by this fraction before testing fingertips
    held_min_expand_px: float = 20.0     # ...but by at least this many work-res px (thin objects like pens)
    held_min_score: float = 0.4          # hand cue: fraction of fingertips inside the box (2 of 5) ...
    held_min_landmarks: int = 4          # ... or at least this many of the 21 hand landmarks on it
    contact_dilate_px: int = 8           # grow the person silhouette before testing object overlap
    held_min_contact: float = 0.3        # contact cue: fraction of the object mask on the person
    held_min_motion: float = 0.02        # motion cue: travel over ~10 frames / frame diagonal
    edge_margin_frac: float = 0.08       # edge cue: box within this fraction of the frame height of L/R/bottom

    # Pointing
    pointing_enabled: bool = True
    point_cone_deg: float = 18.0          # objects within this angle of the finger ray qualify
    point_fallback_px: float = 40.0       # pointing at the camera: only objects this close to the fingertip
    point_excluded_classes: tuple[str, ...] = ("person",)
    pointing_regions: bool = True         # also target edge-based regions (signs, frames) no detector names
    pointing_text: bool = True            # also target text (whiteboard writing) via DocTR on the iGPU
    text_device: str = "GPU"
    text_every_n: int = 3                 # text doesn't move: run the text detector every N pointing frames

    # Focus state machine (frames)
    acquire_frames: int = 3              # tuned on held_test: 5 -> 3 raised recall 71% -> 80%
    release_frames: int = 25
    release_missing_weight: int = 2      # frames where the locked object isn't detected count this many times
    release_pointed_weight: int = 4      # pointed-at lock + hand no longer pointing: misses count 4x (~0.5 s)
    pointed_release_debounce: int = 3    # ...but only after this many consecutive frames without a pointing gesture

    # Matte
    primary_person_only: bool = True     # keep only the user's region of the person mask (no passers-by)
    user_gate: bool = True               # matte only where RF-DETR sees the user (MediaPipe also keeps jackets, chairs...)
    user_min_confidence: float = 0.5     # the user's own mask; weaker "person" masks count only if they touch a hand
    user_gate_dilate_px: int = 12        # slack for detector lag (~12 Hz) and mask edges, at work resolution
    user_hand_pad_px: int = 18           # grow the hand-landmark hull by this much
    user_gate_hold_s: float = 1.0       # keep the last gate this long when the user isn't detected
    obj_mask_ema: float = 0.6            # weight of the newest object mask
    obj_mask_dilate_px: int = 3
    obj_unseen_hold_s: float = 0.5       # locked object unseen this long: fade its mask, so no "ghost" (0.5 kept held-object sharpness at 94%)
    obj_stand_in_iou: float = 0.3        # locked id missing: a detection overlapping its last mask this much is the same object
    fade_seconds: float = 0.2

    # Compositor
    blur_downscale: int = 4
    blur_ksize: int = 21
