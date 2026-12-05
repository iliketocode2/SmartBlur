"""SmartBlur: background blur that keeps the object you're showing sharp.

    python -m smartblur              # webcam -> OBS Virtual Camera + preview window
    python -m smartblur --no-vcam    # preview window only

Hotkeys (preview window focused): D debug overlay | B SmartBlur on/off | Q / Esc quit
"""

from __future__ import annotations

import argparse
import logging
import statistics
import time
from collections import defaultdict, deque

import cv2
import mediapipe as mp
import numpy as np

from . import intent, overlay
from .capture import LatestFrameCapture
from .compositor import blur_background
from .config import Config
from .focus import FocusStateMachine
from .hands import MediaPipeHandTracker
from .matte import MatteComposer
from .objects import ObjectWorker
from .person import MediaPipePersonMatte

log = logging.getLogger("smartblur")
WINDOW = "SmartBlur (D debug, B toggle, Q quit)"


class StageTimer:
    def __init__(self, window: int = 120) -> None:
        self.samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self.all: dict[str, list[float]] = defaultdict(list)

    def add(self, name: str, ms: float) -> None:
        self.samples[name].append(ms)
        self.all[name].append(ms)

    def p50(self, name: str) -> float:
        s = self.samples.get(name)
        return statistics.median(s) if s else 0.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m smartblur", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--device", default=Config.device, help="NPU | GPU | CPU | CPU-ORT")
    ap.add_argument("--model", default=Config.model_id, help="Roboflow model id / alias")
    ap.add_argument("--no-vcam", action="store_true", help="don't send to the OBS Virtual Camera")
    ap.add_argument("--no-preview", action="store_true", help="no preview window (headless)")
    ap.add_argument("--debug", action="store_true", help="start with the debug overlay on")
    ap.add_argument("--record", help="also write the output video to this .mp4 path")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds")
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    cfg = Config(device=args.device, model_id=args.model)
    sx, sy = cfg.frame_w / cfg.work_w, cfg.frame_h / cfg.work_h

    capture = LatestFrameCapture(args.source or args.camera, cfg.frame_w, cfg.frame_h, cfg.fps)
    person = MediaPipePersonMatte()
    hand_tracker = MediaPipeHandTracker(cfg.num_hands)
    log.info("Loading %s ...", cfg.model_id)
    worker = ObjectWorker(cfg, capture).start()
    log.info("Object model on %s", worker.device)
    focus = FocusStateMachine(cfg.acquire_frames, cfg.release_frames)
    matte = MatteComposer(cfg.obj_mask_ema, cfg.obj_mask_dilate_px, cfg.fade_seconds)

    vcam = None
    if not args.no_vcam:
        import pyvirtualcam
        from pyvirtualcam import PixelFormat

        vcam = pyvirtualcam.Camera(cfg.frame_w, cfg.frame_h, cfg.fps, fmt=PixelFormat.BGR, backend="obs")
        log.info("Streaming to %s", vcam.device)
    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), cfg.fps, (cfg.frame_w, cfg.frame_h))

    debug, smart = args.debug, True
    timer = StageTimer()
    last_id, start, last_t, n = 0, time.perf_counter(), time.perf_counter(), 0
    ts_ms = 0
    try:
        while True:
            frame_id, frame = capture.latest(after_id=last_id)
            if frame is None or frame_id == last_id:
                if capture.ended:
                    break
                continue
            last_id = frame_id
            now = time.perf_counter()
            dt, last_t = now - last_t, now
            t_loop = now

            work = cv2.resize(frame, (cfg.work_w, cfg.work_h), interpolation=cv2.INTER_AREA)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(work, cv2.COLOR_BGR2RGB))
            ts_ms = max(ts_ms + 1, int((now - start) * 1000))   # MediaPipe needs strictly increasing timestamps

            t = time.perf_counter()
            person_alpha = person.process(image, ts_ms)
            timer.add("matte", (time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            hands = hand_tracker.process(image, ts_ms)
            timer.add("hands", (time.perf_counter() - t) * 1000)

            obj = worker.latest()
            det = obj.detections if obj is not None else None
            cand = None
            if det is not None and len(det) and hands:
                cand = intent.select_held(
                    [h.points for h in hands], det.xyxy, det.data["class_name"], det.tracker_id,
                    excluded=cfg.held_excluded_classes, expand=cfg.held_box_expand, min_score=cfg.held_min_score)
            snap = focus.update(cand.track_id if cand else None)
            if snap.changed:
                if snap.locked_id is None:
                    log.info("focus released")
                else:
                    name = det.data["class_name"][cand.index] if cand else "?"
                    log.info("focus locked: %s #%s", name, snap.locked_id)

            obj_mask = None
            if snap.locked_id is not None and det is not None and det.mask is not None and det.tracker_id is not None:
                rows = np.flatnonzero(det.tracker_id == snap.locked_id)
                if rows.size:
                    obj_mask = det.mask[rows[0]]
            alpha = matte.update(person_alpha, obj_mask, snap.locked_id is not None, dt)

            t = time.perf_counter()
            out = blur_background(frame, alpha if smart else person_alpha, cfg.blur_downscale, cfg.blur_ksize)
            timer.add("composite", (time.perf_counter() - t) * 1000)
            if obj is not None:
                timer.add("detector", obj.latency_ms)
            timer.add("loop", (time.perf_counter() - t_loop) * 1000)

            n += 1
            if debug:
                fps = 1000 / max(timer.p50("loop"), 1e-3)
                hud = [
                    f"{'SMART' if smart else 'PERSON-ONLY'} blur | loop {timer.p50('loop'):.0f} ms (~{min(fps, cfg.fps):.0f} fps)",
                    f"matte {timer.p50('matte'):.0f} | hands {timer.p50('hands'):.0f} | "
                    f"composite {timer.p50('composite'):.0f} ms",
                    f"RF-DETR {worker.device} {timer.p50('detector'):.0f} ms",
                ]
                out = overlay.draw(out, hands, det, snap, (sx, sy), hud)

            if vcam is not None:
                vcam.send(out)
            if writer is not None:
                writer.write(out)
            if not args.no_preview:
                cv2.imshow(WINDOW, out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("d"):
                    debug = not debug
                if key == ord("b"):
                    smart = not smart
                    log.info("SmartBlur %s", "on" if smart else "off (person-only baseline)")
            if args.seconds and time.perf_counter() - start > args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.perf_counter() - start
        worker.close()
        capture.close()
        person.close()
        hand_tracker.close()
        if vcam is not None:
            vcam.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print(f"\n{n} frames in {elapsed:.1f}s = {n / max(elapsed, 1e-6):.1f} fps output")
        for name, xs in timer.all.items():
            if xs:
                print(f"  {name:10s} p50 {statistics.median(xs):6.1f} ms   p95 {sorted(xs)[int(0.95 * (len(xs) - 1))]:6.1f} ms")


if __name__ == "__main__":
    main()
