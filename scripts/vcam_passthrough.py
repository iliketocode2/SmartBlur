"""Day-1 spike: pass webcam frames through to the OBS Virtual Camera unchanged.

Start this, then pick "OBS Virtual Camera" in Zoom / Meet. A small FPS stamp is
drawn so you can confirm frames are arriving. Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import time

import cv2
import pyvirtualcam
from pyvirtualcam import PixelFormat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = run until Ctrl+C)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam (is another app using it?)")

    with pyvirtualcam.Camera(args.width, args.height, args.fps, fmt=PixelFormat.BGR, backend="obs") as cam:
        print(f"Streaming to {cam.device}. Select it in Zoom/Meet. Ctrl+C to stop.")
        start = t0 = time.perf_counter()
        n, fps = 0, 0.0
        try:
            while not args.seconds or time.perf_counter() - start < args.seconds:
                ok, frame = cap.read()
                if not ok:
                    continue
                if frame.shape[1] != args.width or frame.shape[0] != args.height:
                    frame = cv2.resize(frame, (args.width, args.height))
                n += 1
                if n % 30 == 0:
                    now = time.perf_counter()
                    fps, t0 = 30 / (now - t0), now
                cv2.putText(frame, f"SmartBlur passthrough {fps:4.1f} fps", (16, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cam.send(frame)
                cam.sleep_until_next_frame()
        except KeyboardInterrupt:
            pass
        total = time.perf_counter() - start
        print(f"Sent {n} frames in {total:.1f}s ({n / total:.1f} fps average)")
    cap.release()


if __name__ == "__main__":
    main()
