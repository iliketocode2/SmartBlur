"""Day-1 benchmark: per-stage latency of every SmartBlur component on this machine.

Captures a short burst of frames (webcam or --source video) into memory, then times
each stage on the same frames so numbers are comparable:

  per-frame path : MediaPipe person matte, MediaPipe hands, blur compositor
  object worker  : Roboflow RF-DETR models via `inference` (+ supervision conversion)

Prints p50/p95 per stage and the detector cadence decision from PLAN.md, and writes
a JSON report to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"
RESULTS = ROOT / "eval" / "results"

FRAME_W, FRAME_H = 1280, 720   # camera / virtual-camera resolution
DET_W, DET_H = 640, 360        # resolution handed to the object detector


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summarize(name: str, ms: list[float], extra: dict | None = None) -> dict:
    row = {"stage": name, "n": len(ms), "p50_ms": round(statistics.median(ms), 2),
           "p95_ms": round(pct(ms, 0.95), 2), "mean_ms": round(statistics.fmean(ms), 2)}
    row["fps_equiv"] = round(1000 / row["p50_ms"], 1) if row["p50_ms"] > 0 else None
    if extra:
        row.update(extra)
    return row


def capture_frames(source: str | None, n: int, camera: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(source) if source else cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    if not source:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        raise SystemExit("Could not open video source")
    frames = []
    for _ in range(10 if not source else 0):  # let auto-exposure settle
        cap.read()
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            if source:
                break
            continue
        if f.shape[:2] != (FRAME_H, FRAME_W):
            f = cv2.resize(f, (FRAME_W, FRAME_H))
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit("No frames captured")
    return frames


def bench_mediapipe(frames: list[np.ndarray]) -> tuple[list[dict], list[np.ndarray]]:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    rows = []
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "selfie_segmenter_landscape.tflite")),
        running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))

    seg_ms, hand_ms, mattes, hand_frames, person_cov = [], [], [], 0, []
    for i, f in enumerate(frames):
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = i * 33

        t = time.perf_counter()
        r = seg.segment_for_video(img, ts)
        alpha = r.confidence_masks[0].numpy_view().astype(np.float32)
        seg_ms.append((time.perf_counter() - t) * 1000)
        mattes.append(alpha)
        person_cov.append(float((alpha > 0.5).mean()))

        t = time.perf_counter()
        h = hands.detect_for_video(img, ts)
        hand_ms.append((time.perf_counter() - t) * 1000)
        hand_frames += bool(h.hand_landmarks)

    seg.close()
    hands.close()
    rows.append(summarize("mediapipe_person_matte", seg_ms,
                          {"mean_person_coverage": round(statistics.fmean(person_cov), 3)}))
    rows.append(summarize("mediapipe_hands", hand_ms, {"frames_with_hands": hand_frames}))
    return rows, mattes


MATTE_W, MATTE_H = 256, 144  # alpha is feathered at this resolution, then upsampled


def composite(frame: np.ndarray, alpha: np.ndarray, scale: int = 4, ksize: int = 21) -> np.ndarray:
    """Blur the background at 1/scale resolution, upsample, alpha-blend the sharp foreground.

    All float work on the alpha happens at matte resolution; the full-res blend uses
    cv2.blendLinear. ~7x faster than a numpy float blend at 1280x720.
    """
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (ksize, ksize), 0)
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if alpha.shape[:2] != (MATTE_H, MATTE_W):
        alpha = cv2.resize(alpha, (MATTE_W, MATTE_H), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(alpha, (0, 0), 1)  # feather edges
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.blendLinear(frame, blurred, a, 1.0 - a)


def bench_compositor(frames: list[np.ndarray], mattes: list[np.ndarray]) -> tuple[dict, np.ndarray]:
    ms, out = [], None
    for f, a in zip(frames, mattes):
        t = time.perf_counter()
        out = composite(f, a)
        ms.append((time.perf_counter() - t) * 1000)
    return summarize("compositor_blur_quarter_res", ms), out


def bench_detector(model_id: str, device: str, frames: list[np.ndarray], n: int, warmup: int = 5) -> dict:
    import supervision as sv
    from inference import get_model

    from smartblur.accel import accelerate

    t = time.perf_counter()
    model = get_model(model_id)
    used = accelerate(model, device)
    load_s = time.perf_counter() - t

    small = [cv2.resize(f, (DET_W, DET_H), interpolation=cv2.INTER_AREA) for f in frames[:n]]
    for f in small[:warmup]:
        model.infer(f, confidence=0.4)

    ms, counts, classes = [], [], set()
    for f in small:
        t = time.perf_counter()
        res = model.infer(f, confidence=0.4)[0]
        det = sv.Detections.from_inference(res)
        ms.append((time.perf_counter() - t) * 1000)
        counts.append(len(det))
        classes.update(det.data.get("class_name", []))
    return summarize(f"roboflow_{model_id}@{used}", ms, {
        "model": model_id, "device": used, "load_s": round(load_s, 1), "input": f"{DET_W}x{DET_H}",
        "mean_detections": round(statistics.fmean(counts), 2),
        "classes_seen": sorted(classes)[:15],
    })


def cadence_decision(det_rows: list[dict]) -> dict:
    """Apply the PLAN.md decision gates to the fastest segmentation / detection models."""
    seg = [r for r in det_rows if "seg" in r["model"]]
    det = [r for r in det_rows if "seg" not in r["model"]]
    best_seg = min(seg, key=lambda r: r["p50_ms"]) if seg else None
    best_det = min(det, key=lambda r: r["p50_ms"]) if det else None

    if best_seg and best_seg["p50_ms"] < 50:
        return {"mode": "instance-seg masks", "model": best_seg["stage"], "every_n_frames": 1,
                "note": "fast enough to run every frame in the worker thread; RF-DETR person matte is viable"}
    if best_seg and best_seg["p50_ms"] < 120:
        return {"mode": "instance-seg masks", "model": best_seg["stage"], "every_n_frames": 3}
    if best_seg and best_seg["p50_ms"] < 300:
        return {"mode": "instance-seg masks + mask shifting", "model": best_seg["stage"], "every_n_frames": 5}
    if best_det:
        n = 3 if best_det["p50_ms"] < 120 else 5
        return {"mode": "boxes only -> feathered ellipse mask", "model": best_det["stage"], "every_n_frames": n}
    return {"mode": "undetermined"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file instead of webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--det-frames", type=int, default=30, help="frames per detector benchmark")
    ap.add_argument("--models", default="rfdetr-nano,rfdetr-seg-nano",
                    help="comma-separated Roboflow model aliases")
    ap.add_argument("--devices", default="GPU,CPU-ORT",
                    help="comma-separated: CPU-ORT (stock onnxruntime), CPU, GPU, NPU (OpenVINO)")
    ap.add_argument("--save-preview", action="store_true", help="write a composite preview PNG")
    args = ap.parse_args()

    import torch

    print(f"Capturing {args.frames} frames...")
    frames = capture_frames(args.source, args.frames, args.camera)
    print(f"  got {len(frames)} frames at {frames[0].shape[1]}x{frames[0].shape[0]}")

    rows, mattes = bench_mediapipe(frames)
    comp_row, preview = bench_compositor(frames, mattes)
    rows.append(comp_row)

    det_rows = []
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    for mid in [m.strip() for m in args.models.split(",") if m.strip()]:
        for dev in devices:
            print(f"Benchmarking {mid} on {dev}...")
            try:
                det_rows.append(bench_detector(mid, dev, frames, args.det_frames))
            except Exception as e:  # noqa: BLE001 - keep benchmarking the other models
                print(f"  skipped {mid}@{dev}: {type(e).__name__}: {e}")
    rows += det_rows

    per_frame_ms = sum(r["p50_ms"] for r in rows if not r["stage"].startswith("roboflow_"))
    decision = cadence_decision(det_rows)

    print()
    print(f"{'stage':48s} {'p50 ms':>8s} {'p95 ms':>8s} {'~fps':>7s}")
    for r in rows:
        print(f"{r['stage']:48s} {r['p50_ms']:8.1f} {r['p95_ms']:8.1f} {r['fps_equiv'] or 0:7.1f}")
    print(f"\nPer-frame path (matte + hands + composite): {per_frame_ms:.1f} ms "
          f"-> ~{1000 / per_frame_ms:.0f} fps ceiling on the main thread")
    print(f"Detector decision: {decision}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": stamp,
        "machine": {"cpu": platform.processor(), "python": platform.python_version(),
                    "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available()},
        "frames": len(frames), "frame_size": f"{FRAME_W}x{FRAME_H}",
        "stages": rows, "per_frame_ms_p50": round(per_frame_ms, 1), "decision": decision,
    }
    out = RESULTS / f"bench_{stamp}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"Report: {out}")
    if args.save_preview and preview is not None:
        png = RESULTS / f"preview_{stamp}.png"
        cv2.imwrite(str(png), np.hstack([frames[-1], preview]))
        print(f"Preview: {png}")


if __name__ == "__main__":
    main()
