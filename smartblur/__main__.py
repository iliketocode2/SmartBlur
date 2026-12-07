"""SmartBlur: background blur that keeps the object you're showing sharp.

    python -m smartblur --debug                        # webcam -> OBS Virtual Camera + preview
    python -m smartblur --record-raw recordings/a.mp4  # also save the raw camera feed for replay
    python -m smartblur --source recordings/a.mp4 --sync --no-vcam --no-preview --log out.jsonl
                                                       # deterministic offline replay + per-frame log

Hotkeys (preview window focused): D debug overlay | C side-by-side compare | B SmartBlur on/off | Q / Esc quit
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from collections import defaultdict, deque

import cv2
import mediapipe as mp
import numpy as np

from . import compare, intent, overlay, regions
from .capture import LatestFrameCapture, SequentialCapture
from .compositor import blur_background
from .config import Config
from .focus import FocusStateMachine
from .hands import MediaPipeHandTracker
from .matte import MatteComposer, find_stand_in
from .objects import ObjectWorker
from .perf import tune_process
from .person import MediaPipePersonMatte, UserGate, other_person_boxes, primary_person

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
    ap.add_argument("--sync", action="store_true",
                    help="with --source: process every frame and run detection inline (deterministic eval)")
    ap.add_argument("--det-ratio", type=float, default=1.0,
                    help="with --sync: run detection on this share of frames, to mimic the live detector rate "
                         "(live: 12 Hz detector / ~17 fps loop = 0.68)")
    ap.add_argument("--device", default=Config.device, help="NPU | GPU | CPU | CPU-ORT")
    ap.add_argument("--model", default=Config.model_id, help="Roboflow model id / alias")
    ap.add_argument("--no-vcam", action="store_true", help="don't send to the OBS Virtual Camera")
    ap.add_argument("--no-preview", action="store_true", help="no preview window (headless)")
    ap.add_argument("--debug", action="store_true", help="start with the debug overlay on")
    ap.add_argument("--compare", action="store_true",
                    help="start in side-by-side mode: standard (person-only) blur | SmartBlur")
    ap.add_argument("--record", help="write the output video to this .mp4 path")
    ap.add_argument("--record-raw", help="write the raw camera frames to this .mp4 path (for replay)")
    ap.add_argument("--log", help="write a per-frame JSONL log (hands, detections, cues, focus)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any Config field, e.g. --set det_confidence=0.3 (repeatable)")
    return ap.parse_args()


def apply_overrides(cfg: Config, pairs: list[str]) -> None:
    for pair in pairs:
        key, _, raw = pair.partition("=")
        if not hasattr(cfg, key):
            raise SystemExit(f"--set: unknown config field {key!r}")
        current = getattr(cfg, key)
        value = raw.lower() in ("1", "true", "yes") if isinstance(current, bool) else type(current)(raw)
        setattr(cfg, key, value)
        log.info("config %s = %r", key, value)


def frame_log(frame_id: int, t: float, hands, evidence, cand, snap) -> dict:
    return {
        "frame": frame_id, "t": round(t, 3),
        "hands": len(hands),
        "objects": [{"id": e.track_id, "cls": e.class_name, "tips": round(e.fingertips, 2), "lms": e.landmarks,
                     "contact": round(e.contact, 2), "motion": round(e.motion, 3), "edge": e.edge} for e in evidence],
        "evidence": None if cand is None else {"id": cand.track_id, "reason": cand.reason},
        "state": snap.state.value, "locked": snap.locked_id,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    applied = tune_process()
    if applied:
        log.info("Process tuning: %s", ", ".join(applied))
    cfg = Config(device=args.device, model_id=args.model)
    apply_overrides(cfg, args.set)
    sx, sy = cfg.frame_w / cfg.work_w, cfg.frame_h / cfg.work_h
    sync = bool(args.sync and args.source)

    if sync:
        capture = SequentialCapture(args.source, cfg.frame_w, cfg.frame_h)
    else:
        capture = LatestFrameCapture(args.source or args.camera, cfg.frame_w, cfg.frame_h, cfg.fps)
    person = MediaPipePersonMatte()
    user_gate = UserGate(cfg.user_min_confidence, cfg.user_gate_dilate_px, cfg.user_hand_pad_px,
                         cfg.user_gate_hold_s) if cfg.user_gate else None
    hand_tracker = MediaPipeHandTracker(cfg.num_hands, cfg.hand_detection_confidence,
                                        cfg.hand_presence_confidence, cfg.hand_tracking_confidence)
    log.info("Loading %s ...", cfg.model_id)
    worker = ObjectWorker(cfg, None if sync else capture)
    if not sync:
        worker.start()
    log.info("Object model on %s%s", worker.device, " (sync)" if sync else "")
    focus = FocusStateMachine(cfg.acquire_frames, cfg.release_frames, cfg.release_missing_weight)
    matte = MatteComposer(cfg.obj_mask_ema, cfg.obj_mask_dilate_px, cfg.fade_seconds, cfg.obj_unseen_hold_s)
    region_tracker = regions.RegionTracker()
    text_finder = None
    if cfg.pointing_text:
        try:
            from .text import TextFinder

            text_finder = TextFinder(cfg.text_device)
            log.info("Text detector on OpenVINO-%s", text_finder.device)
        except Exception as e:  # noqa: BLE001 - optional feature; keep running without it
            log.warning("Text pointing disabled: %s", e)
    text_boxes = np.zeros((0, 4), np.float32)
    pointing_frames = 0
    lock_reason: str | None = None
    no_ray_streak = 0
    motion = intent.MotionHistory(window=10, diag=float(np.hypot(cfg.work_w, cfg.work_h)))

    vcam = None
    if not args.no_vcam:
        import pyvirtualcam
        from pyvirtualcam import PixelFormat

        vcam = pyvirtualcam.Camera(cfg.frame_w, cfg.frame_h, cfg.fps, fmt=PixelFormat.BGR, backend="obs")
        log.info("Streaming to %s", vcam.device)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.record, fourcc, cfg.fps, (cfg.frame_w, cfg.frame_h)) if args.record else None
    raw_writer = cv2.VideoWriter(args.record_raw, fourcc, cfg.fps, (cfg.frame_w, cfg.frame_h)) if args.record_raw else None
    jsonl = open(args.log, "w", encoding="utf-8") if args.log else None

    debug, smart, compare_mode = args.debug, True, args.compare
    timer = StageTimer()
    last_id, start, last_t, n, ts_ms = 0, time.perf_counter(), time.perf_counter(), 0, 0
    last_obj_frame = -1
    det_credit = 1.0
    try:
        while True:
            frame_id, frame = capture.latest(after_id=last_id)
            if frame is None or frame_id == last_id:
                if capture.ended:
                    break
                continue
            last_id = frame_id
            now = time.perf_counter()
            if sync:   # replay on the clip's own clock so results don't depend on machine speed
                dt = 1.0 / capture.fps
                ts_ms = int(frame_id * 1000 / capture.fps)
            else:
                dt = now - last_t
                ts_ms = max(ts_ms + 1, int((now - start) * 1000))   # MediaPipe needs increasing timestamps
            last_t = t_loop = now
            if raw_writer is not None:
                raw_writer.write(frame)

            work = cv2.resize(frame, (cfg.work_w, cfg.work_h), interpolation=cv2.INTER_AREA)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(work, cv2.COLOR_BGR2RGB))

            t = time.perf_counter()
            hands = hand_tracker.process(image, ts_ms)
            timer.add("hands", (time.perf_counter() - t) * 1000)

            if sync:
                det_credit += args.det_ratio
                if det_credit >= 1.0:
                    det_credit -= 1.0
                    worker.detect_sync(frame_id, frame)
            obj = worker.latest()
            det = obj.detections if obj is not None else None
            if obj is not None and obj.frame_id != last_obj_frame and det.tracker_id is not None:
                motion.update(det.tracker_id, det.xyxy)
                last_obj_frame = obj.frame_id

            t = time.perf_counter()
            person_alpha = raw_alpha = person.process(image, ts_ms)   # raw = what Zoom/Meet would use
            if cfg.primary_person_only and det is not None and len(det):   # drop passers-by
                pts = np.concatenate([h.points for h in hands]) if hands else None
                others = other_person_boxes(det.xyxy, det.data["class_name"], det.confidence, person_alpha, pts)
                person_alpha = primary_person(person_alpha, pts, others)
            contact_alpha = person_alpha   # contact cue: ungated, so a hand the gate trims still counts
            if user_gate is not None:   # drop what only *looks* like a person (jackets, chairs)
                gate = user_gate.update(obj.people if obj is not None else None,
                                        obj.frame_id if obj is not None else None,
                                        [h.points for h in hands], person_alpha.shape, dt)
                if gate is not None:
                    person_alpha = person_alpha * gate
            timer.add("matte", (time.perf_counter() - t) * 1000)

            evidence, cand = [], None
            if det is not None and len(det):
                person_dil = intent.dilate_person(contact_alpha, cfg.contact_dilate_px)
                evidence = intent.gather_evidence(
                    [h.points for h in hands], det.xyxy, det.data["class_name"], det.tracker_id,
                    masks=det.mask, person_dilated=person_dil, motion=motion,
                    excluded=cfg.held_excluded_classes, expand=cfg.held_box_expand, min_px=cfg.held_min_expand_px,
                    frame_size=(cfg.work_w, cfg.work_h), edge_margin=cfg.edge_margin_frac * cfg.work_h)
                cand = intent.choose(evidence, focus.locked_id, det.xyxy,
                                     min_fingertips=cfg.held_min_score, min_landmarks=cfg.held_min_landmarks,
                                     min_contact=cfg.held_min_contact, min_motion=cfg.held_min_motion)
            rays = []
            if cfg.pointing_enabled:
                rays = [r for r in (intent.pointing_ray(h.points) for h in hands) if r is not None]
            pointed_dbg: list[dict] = []
            live_regions: list = []
            if rays and (cfg.pointing_regions or text_finder is not None):
                t = time.perf_counter()
                if text_finder is not None:   # async on the iGPU: submit, collect a later frame
                    done = text_finder.poll(person_alpha)
                    if done is not None:
                        text_boxes = done
                    if pointing_frames % cfg.text_every_n == 0:
                        text_finder.submit(frame)
                    timer.add("text", (time.perf_counter() - t) * 1000)
                    pointing_frames += 1
                proposals = regions.propose(work, person_alpha) if cfg.pointing_regions else np.zeros((0, 4), np.float32)
                if len(text_boxes):   # text grouping beats edge blobs where they overlap
                    keep = regions.iou(proposals, text_boxes).max(axis=1) < 0.1 if len(proposals) else []
                    proposals = np.concatenate([proposals[keep] if len(proposals) else proposals, text_boxes])
                live_regions = regions.drop_overlapping(
                    region_tracker.update(proposals), det.xyxy if det is not None and len(det) else None)
                timer.add("regions", (time.perf_counter() - t) * 1000)
            elif not rays:
                pointing_frames, text_boxes = 0, np.zeros((0, 4), np.float32)
            if rays:
                det_n = len(det) if det is not None else 0
                boxes = np.concatenate([det.xyxy if det_n else np.zeros((0, 4), np.float32),
                                        np.array([r.box for r in live_regions], np.float32).reshape(-1, 4)])
                names = (list(det.data["class_name"]) if det_n else []) + ["region"] * len(live_regions)
                ids = ((list(det.tracker_id) if det_n and det.tracker_id is not None else [-1] * det_n)
                       + [r.track_id for r in live_regions])
                if len(boxes):
                    pointed, pointed_dbg = intent.select_pointed(
                        rays, [h.points for h in hands], boxes, names, ids,
                        excluded=cfg.point_excluded_classes, cone_deg=cfg.point_cone_deg,
                        fallback_px=cfg.point_fallback_px, held_landmarks=cfg.held_min_landmarks,
                        expand=cfg.held_box_expand, min_px=cfg.held_min_expand_px,
                        diag=float(np.hypot(cfg.work_w, cfg.work_h)))
                    cand = intent.merge(cand, pointed, focus.locked_id)
            locked_region = region_tracker.get(focus.locked_id) if focus.locked_id is not None else None
            locked_visible = locked_region is not None or (
                focus.locked_id is not None and det is not None and det.tracker_id is not None
                and bool(np.any(det.tracker_id == focus.locked_id)))
            stand_in, stand_in_for = None, focus.locked_id   # the locked object, under a new track id
            if (not locked_visible and focus.locked_id is not None and focus.locked_id < regions.REGION_ID_BASE
                    and det is not None and det.mask is not None and len(det)):
                # only an object that is still being held can stand in: a hand on it, or touching
                # you. Something the object was put down on or in front of is neither.
                held_rows = {e.index for e in evidence
                             if e.hand_cue(cfg.held_min_score, cfg.held_min_landmarks)
                             or e.contact >= cfg.held_min_contact}
                stand_in = find_stand_in(matte.last_mask, det.mask, det.data["class_name"],
                                         cfg.held_excluded_classes, cfg.obj_stand_in_iou, allowed=held_rows)
                locked_visible = stand_in is not None
            if cand is not None and cand.track_id == focus.locked_id:
                lock_reason = cand.reason          # what currently supports the lock
            no_ray_streak = 0 if rays else no_ray_streak + 1   # debounce one-frame gesture dropouts
            pointed_gone = lock_reason == "pointed" and no_ray_streak >= cfg.pointed_release_debounce
            snap = focus.update(cand.track_id if cand else None, locked_visible,
                                cfg.release_pointed_weight if pointed_gone else 1)
            if snap.changed:
                lock_reason = cand.reason if (cand is not None and cand.track_id == snap.locked_id) else None
                if snap.locked_id is None:
                    log.info("focus released")
                else:
                    name = "region" if snap.locked_id >= regions.REGION_ID_BASE else (
                        det.data["class_name"][cand.index] if cand and det is not None and cand.index < len(det) else "?")
                    log.info("focus locked: %s #%s (%s)", name, snap.locked_id, cand.reason if cand else "?")
            if jsonl is not None:
                row = frame_log(frame_id, now - start, hands, evidence, cand, snap)
                row["rays"] = [{"o": [round(float(v), 1) for v in r.origin],
                                "d": [round(float(v), 3) for v in r.direction],
                                "len": round(r.length_ratio, 2)} for r in rays]
                row["pointed"] = pointed_dbg
                row["regions"] = len(live_regions)

            obj_mask = None
            region = region_tracker.get(snap.locked_id) if snap.locked_id is not None else None
            if region is not None:   # pointed-at surface region: its whole (padded) box goes sharp
                obj_mask = regions.box_mask(region.box, (cfg.work_h, cfg.work_w))
            elif snap.locked_id is not None and det is not None and det.mask is not None and det.tracker_id is not None:
                rows = np.flatnonzero(det.tracker_id == snap.locked_id)
                if rows.size:
                    obj_mask = det.mask[rows[0]]
                elif stand_in is not None and snap.locked_id == stand_in_for:
                    obj_mask = det.mask[stand_in]
            alpha = matte.update(person_alpha, obj_mask, snap.locked_id is not None, dt, key=snap.locked_id)
            if jsonl is not None:
                row["obj_seen"] = obj_mask is not None
                row["obj_w"] = round(matte.object_weight, 3)   # how sharp the focused object is drawn
                jsonl.write(json.dumps(row) + "\n")

            t = time.perf_counter()
            out = blur_background(frame, alpha if smart else raw_alpha, cfg.blur_downscale, cfg.blur_ksize)
            timer.add("composite", (time.perf_counter() - t) * 1000)
            if obj is not None:
                timer.add("detector", obj.latency_ms)
            timer.add("loop", (time.perf_counter() - t_loop) * 1000)

            n += 1
            if debug:
                fps = 1000 / max(timer.p50("loop"), 1e-3)
                hud = [
                    f"{'SMART' if smart else 'PERSON-ONLY'} blur | loop {timer.p50('loop'):.0f} ms (~{min(fps, cfg.fps):.0f} fps)",
                    f"matte {timer.p50('matte'):.0f} | hands {timer.p50('hands'):.0f} ({len(hands)} seen) | "
                    f"composite {timer.p50('composite'):.0f} ms",
                    f"RF-DETR {worker.device} {timer.p50('detector'):.0f} ms"
                    + (f" | evidence: {cand.reason}" if cand else ""),
                ]
                cues = {e.track_id: e for e in evidence}
                out = overlay.draw(out, hands, det, snap, (sx, sy), hud, cues, rays, cfg.point_cone_deg, live_regions)

            if compare_mode:   # left: what Zoom/Meet do today; right: SmartBlur (+ overlay if on)
                baseline = blur_background(frame, raw_alpha, cfg.blur_downscale, cfg.blur_ksize)
                label = None
                if snap.locked_id is not None:
                    reg = region_tracker.get(snap.locked_id)
                    if reg is not None:
                        is_text = len(text_boxes) and regions.iou(reg.box[None], text_boxes).max() > 0.3
                        label = "writing" if is_text else "that"
                    elif det is not None and det.tracker_id is not None:
                        rows = np.flatnonzero(det.tracker_id == snap.locked_id)
                        label = str(det.data["class_name"][rows[0]]) if rows.size else "object"
                out = compare.side_by_side(baseline, out, compare.describe(lock_reason, label))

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
                if key == ord("c"):
                    compare_mode = not compare_mode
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
        for w in (vcam, ):
            if w is not None:
                w.close()
        for w in (writer, raw_writer):
            if w is not None:
                w.release()
        if jsonl is not None:
            jsonl.close()
        cv2.destroyAllWindows()
        print(f"\n{n} frames in {elapsed:.1f}s = {n / max(elapsed, 1e-6):.1f} fps output")
        for name, xs in timer.all.items():
            if xs:
                print(f"  {name:10s} p50 {statistics.median(xs):6.1f} ms   p95 {sorted(xs)[int(0.95 * (len(xs) - 1))]:6.1f} ms")


if __name__ == "__main__":
    main()
