"""Pre-demo environment check. Run this ~10 minutes before presenting.

Checks: Python version, package imports, model files, webcam, OBS virtual camera.
Exit code is non-zero if anything required fails.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OBS_PATHS = [
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "obs-studio" / "bin" / "64bit" / "obs64.exe",
]

failures: list[str] = []
warnings: list[str] = []


def check(label: str, ok: bool, detail: str = "", required: bool = True) -> None:
    tag = "PASS" if ok else ("FAIL" if required else "WARN")
    print(f"[{tag}] {label}{(' - ' + detail) if detail else ''}")
    if not ok:
        (failures if required else warnings).append(label)


def main() -> int:
    v = sys.version_info
    check("python 3.11-3.13", (3, 11) <= v[:2] <= (3, 13), sys.version.split()[0])

    for mod in ["numpy", "cv2", "mediapipe", "supervision", "trackers", "pyvirtualcam", "inference"]:
        try:
            m = importlib.import_module(mod)
            check(f"import {mod}", True, str(getattr(m, "__version__", "")))
        except Exception as e:  # noqa: BLE001 - report any import failure
            check(f"import {mod}", False, f"{type(e).__name__}: {e}")

    try:
        import openvino as ov

        devs = list(ov.Core().available_devices)
        check("OpenVINO GPU/NPU for RF-DETR", any(d in devs for d in ("GPU", "NPU")), ", ".join(devs),
              required=False)
    except Exception as e:  # noqa: BLE001
        check("OpenVINO GPU/NPU for RF-DETR", False, f"{type(e).__name__}: {e} (detector falls back to CPU)",
              required=False)

    for name in ["selfie_segmenter_landscape.tflite", "hand_landmarker.task"]:
        p = MODELS / name
        check(f"model {name}", p.exists(), "" if p.exists() else "run scripts/download_models.py")

    import cv2

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    ok = cap.isOpened()
    shape = None
    if ok:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, frame = cap.read()
        shape = frame.shape if ok else None
        if ok:  # a camera held by another app yields black frames at ~1 fps
            for _ in range(3):
                ok, frame = cap.read()
            live = bool(ok) and frame.max() >= 8
    cap.release()
    check("webcam 0 readable", bool(ok), f"frame {shape}" if shape else "is another app using the camera?")
    if ok:
        check("webcam 0 delivering live frames", live,
              "" if live else "black frames: close Zoom/Meet/OBS or other SmartBlur runs using the camera")

    obs_installed = any(p.exists() for p in OBS_PATHS)
    check("OBS Studio installed", obs_installed, "" if obs_installed else "winget install OBSProject.OBSStudio", required=False)

    try:
        import pyvirtualcam

        with pyvirtualcam.Camera(1280, 720, 30, backend="obs") as cam:
            check("OBS virtual camera usable", True, cam.device)
    except Exception as e:  # noqa: BLE001
        check("OBS virtual camera usable", False, f"{type(e).__name__}: {e}", required=False)

    print()
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    if warnings:
        print(f"OK with warnings: {', '.join(warnings)} (preview-only mode still works)")
    else:
        print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
