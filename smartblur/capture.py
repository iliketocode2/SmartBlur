"""Threaded frame source that only ever hands out the newest frame (stale frames are dropped)."""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)


class LatestFrameCapture:
    def __init__(self, source: int | str, width: int, height: int, fps: int = 30, loop: bool = False) -> None:
        self.is_file = isinstance(source, str)
        self.cap = cv2.VideoCapture(source) if self.is_file else cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source {source!r} (is another app using the camera?)")
        self.size = (width, height)
        self.loop = loop
        self.file_period = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or fps) if self.is_file else 0.0

        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._running = True
        self.ended = False
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        next_t = time.perf_counter()
        black_streak, warned = 0, False
        while self._running:
            ok, frame = self.cap.read()
            if ok and not self.is_file:
                # Windows hands a second app all-black frames at ~1 fps while another app holds the camera.
                black_streak = black_streak + 1 if frame[::16, ::16].max() < 8 else 0
                if black_streak == 3 and not warned:
                    log.warning("Webcam is returning black frames: another app (Zoom, Meet, a previous "
                                "SmartBlur/passthrough run) is probably using the camera, or the privacy "
                                "shutter is closed.")
                    warned = True
            if not ok:
                if self.is_file and self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if self.is_file:
                    self.ended = True
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.005)
                continue
            if (frame.shape[1], frame.shape[0]) != self.size:
                frame = cv2.resize(frame, self.size)
            with self._cond:
                self._frame = frame
                self._frame_id += 1
                self._cond.notify_all()
            if self.is_file:  # play files back in real time
                next_t += self.file_period
                time.sleep(max(0.0, next_t - time.perf_counter()))

    def latest(self, after_id: int = 0, timeout: float = 1.0) -> tuple[int, np.ndarray | None]:
        """Block until a frame newer than `after_id` exists; return (frame_id, frame)."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id > after_id or self.ended, timeout=timeout)
            return self._frame_id, self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class SequentialCapture:
    """Deterministic file reader for offline evaluation: every frame, in order, as fast as consumed.

    Same `latest()` interface as LatestFrameCapture, but never drops frames, so a clip
    replayed with `--sync` gives identical results run to run.
    """

    is_file = True

    def __init__(self, path: str, width: int, height: int) -> None:
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open {path!r}")
        self.size = (width, height)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.ended = False
        self._frame_id = 0

    def latest(self, after_id: int = 0, timeout: float = 1.0) -> tuple[int, np.ndarray | None]:
        ok, frame = self.cap.read()
        if not ok:
            self.ended = True
            return self._frame_id, None
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self._frame_id += 1
        return self._frame_id, frame

    def close(self) -> None:
        self.cap.release()
