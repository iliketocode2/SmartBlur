"""Background object worker: Roboflow RF-DETR-Seg via `inference`, tracked with ByteTrack.

Runs as fast as the accelerator allows on the newest frame and publishes the latest
result. The main loop reads that result without ever waiting on it.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from .accel import accelerate
from .capture import LatestFrameCapture
from .config import Config

log = logging.getLogger(__name__)


@dataclass
class ObjectResult:
    frame_id: int
    detections: sv.Detections   # work-resolution boxes, masks, class_name, tracker_id
    latency_ms: float
    people: sv.Detections | None = None   # every "person", before the size filter and tracker (for the user gate)


class ObjectWorker:
    def __init__(self, cfg: Config, capture: LatestFrameCapture | None) -> None:
        from inference import get_model

        self.cfg = cfg
        self.capture = capture
        self.model = get_model(cfg.model_id)
        self.device = accelerate(self.model, cfg.device)
        if self.device == "CPU-ORT" and cfg.device.upper() == "NPU":
            self.device = accelerate(self.model, "GPU")   # NPU missing: try the iGPU next
        self.tracker = ByteTrackTracker(
            frame_rate=cfg.fps, track_activation_threshold=cfg.det_confidence,
            high_conf_det_threshold=cfg.tracker_high_conf or cfg.det_confidence,   # 0.6 default: low-conf objects stay id -1
            lost_track_buffer=15, minimum_consecutive_frames=1,
        )
        self._lock = threading.Lock()
        self._result: ObjectResult | None = None
        self._running = True
        self._thread = threading.Thread(target=self._run, name="objects", daemon=True)

    def start(self) -> "ObjectWorker":
        self._thread.start()
        return self

    def _detect(self, frame: np.ndarray) -> tuple[sv.Detections, sv.Detections]:
        """Return (tracked objects, all people). The user is usually bigger than
        `max_object_area_frac`, so people are kept aside before that filter drops them."""
        cfg = self.cfg
        small = cv2.resize(frame, (cfg.work_w, cfg.work_h), interpolation=cv2.INTER_AREA)
        det = sv.Detections.from_inference(self.model.infer(small, confidence=cfg.det_confidence)[0])
        if len(det) == 0:
            return det, det
        people = det[det.data["class_name"] == "person"]
        area_frac = det.box_area / float(cfg.work_w * cfg.work_h)
        det = det[area_frac <= cfg.max_object_area_frac]
        return self.tracker.update(det), people

    def _run(self) -> None:
        last_id = 0
        period = 1.0 / self.cfg.det_max_hz if self.cfg.det_max_hz > 0 else 0.0
        next_t = time.perf_counter()
        while self._running:
            wait = next_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            next_t = time.perf_counter() + period
            frame_id, frame = self.capture.latest(after_id=last_id, timeout=0.5)
            if frame is None or frame_id == last_id:
                if self.capture.ended:
                    return
                continue
            last_id = frame_id
            t = time.perf_counter()
            try:
                det, people = self._detect(frame)
            except Exception:  # noqa: BLE001 - never let the worker die mid-demo
                log.exception("object detection failed")
                continue
            res = ObjectResult(frame_id, det, (time.perf_counter() - t) * 1000, people)
            with self._lock:
                self._result = res

    def detect_sync(self, frame_id: int, frame: np.ndarray) -> ObjectResult:
        """Run detection inline (deterministic offline evaluation). Don't mix with start()."""
        t = time.perf_counter()
        det, people = self._detect(frame)
        res = ObjectResult(frame_id, det, (time.perf_counter() - t) * 1000, people)
        with self._lock:
            self._result = res
        return res

    def latest(self) -> ObjectResult | None:
        with self._lock:
            return self._result

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
