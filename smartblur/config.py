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
    det_confidence: float = 0.35
    max_object_area_frac: float = 0.35   # ignore boxes covering more of the frame than this
    held_excluded_classes: tuple[str, ...] = field(default=DEFAULT_HELD_EXCLUDED)

    # Hands
    num_hands: int = 2

    # Held-object intent
    held_box_expand: float = 0.15        # grow the object box by this fraction before testing fingertips
    held_min_score: float = 0.4          # fraction of fingertips inside the box (2 of 5)

    # Focus state machine (frames)
    acquire_frames: int = 5
    release_frames: int = 15

    # Matte
    obj_mask_ema: float = 0.6            # weight of the newest object mask
    obj_mask_dilate_px: int = 3
    fade_seconds: float = 0.2

    # Compositor
    blur_downscale: int = 4
    blur_ksize: int = 21
