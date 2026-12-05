# SmartBlur: plan

A background blur for video calls that keeps an object sharp when you hold it up or point at it.
It is built for Roboflow's "Build with Roboflow" exercise: about 3 days of work, then a 5-minute talk and questions.
The brief is open-ended; for engineering and product roles it suggests extending the product.

## Feasibility (research findings)

- **Getting video into Zoom and Meet:**
  - The working route is Python → `pyvirtualcam` (`backend='obs'`, BGR, 1280x720 at 30 fps) → the **OBS Virtual Camera** device.
  - That device works in the Zoom desktop app and in Meet in Chrome. OBS Studio 28 or later must be installed but not running.
  - Zoom Apps and Meet Add-ons cannot change the outgoing video frames.
  - A Chrome extension that patches `getUserMedia` would mean rewriting everything in JavaScript, so we skip it.
- **Built-in effects must be off:**
  - Zoom: background set to None, Studio Effects and touch-up off, HD on.
  - Meet: visual effects and framing off.
  - Windows Studio Effects blur off.
- **Prior art:** every built-in blur uses a person-only mask, so held objects get blurred. No shipping product decides what stays sharp based on what the user is showing. That is SmartBlur's angle: *intent-gated, object-aware foreground*.
- **Gaze is out:**
  - Roboflow removed L2CS gaze from `inference` in version 1.2.8; it now returns HTTP 410.
  - It is also a weak signal, because people look at the screen, not the object.
  - It goes on the future-work list.
- **Hand-object detectors are too slow:** 100DOH and EgoHOS run at 1–2 fps. We use geometric rules instead.
- **Speed budget:** at least 15 fps (30 is the target) and under 100 ms of added latency.

## Day 1 results (2026-12-05)

**Machine:** Intel Core Ultra 9 288V, with an Arc 140V iGPU and an NPU; no NVIDIA GPU. The run was **on battery, on the Balanced power plan, with Docker and Chrome loading the CPU**, so the CPU figures are pessimistic.

**Environment:**
- Smart App Control blocks unsigned Python builds, including `uv`'s managed Python, so the venv is built from the signed python.org **3.13** (`scripts/setup.ps1`).
- `inference` 1.10 and `mediapipe` 1.3 install side by side with no conflict.
- Pre-trained RF-DETR models load without an API key.

**OpenVINO finding:**
- `inference` passes ONNX Runtime provider names with no device option, so the OpenVINO execution provider always runs on the CPU.
- `smartblur/accel.py` swaps in a model compiled directly with OpenVINO and keeps Roboflow's pre- and post-processing.
- Outputs match the CPU path: the same class, confidence within 0.01, and mask area within 0.6%.

| Stage (p50, end-to-end) | ms |
|---|---|
| MediaPipe person matte | 8–10 |
| MediaPipe hands | 16–34 |
| Compositor (blur at 1/4 res, `cv2.blendLinear`; first version took 59 ms) | 8–17 |
| RF-DETR-nano, OpenVINO GPU / NPU | 25 / 29 |
| **RF-DETR-seg-nano, OpenVINO GPU / NPU** | **42 / 40** |
| RF-DETR-seg-nano, stock ONNX Runtime CPU | 360–2,600 (noisy) |

**Decisions:**
- **Object masks:** RF-DETR-seg-nano runs on the **NPU** in the worker thread, as often as it can (about 25 fps). The CPU stays free for MediaPipe, and the GPU is the fallback. The "boxes-only ellipse" fallback isn't needed.
- **Roboflow-only person matte:** viable (`--matte rfdetr`, about 24 fps on the GPU). It's worth showing in Q&A.
- **Still open:**
  - Install OBS (`winget install OBSProject.OBSStudio`), then test the passthrough in Zoom and Meet.
  - Re-run `eval/bench.py` plugged in, on the Best performance power plan, with Docker closed.
  - Start the fine-tune on Roboflow.

## Architecture

**Model choice:**

| Part | Model | Runs |
|---|---|---|
| Person matte | MediaPipe Selfie Segmenter (landscape) | Every frame, CPU |
| Hand landmarks | MediaPipe Hand Landmarker | Every frame, CPU |
| Object detection and masks | Roboflow RF-DETR-Seg-Nano via `inference` | Background thread, every N frames, only while a hand is visible |
| Tracking | ByteTrack (`trackers` package) | With the detector |
| Box smoothing | `sv.DetectionsSmoother` | With the detector |

The person matte and the hand tracker sit behind interfaces, so a Roboflow-only mode (`--matte rfdetr`) can replace MediaPipe.

```
smartblur/
  __main__.py    CLI: --camera --no-vcam --debug --compare --record --source clip.mp4 --matte
  config.py      every threshold in one dataclass (cone angle, dwell, EMA, hysteresis), loaded from YAML
  capture.py     threaded reader that keeps only the latest frame
  person.py      PersonMatte interface (MediaPipe / RF-DETR) -> float alpha
  hands.py       HandTracker -> 21 keypoints per hand + gesture (point / grasp / open)
  objects.py     ObjectWorker thread: RF-DETR-Seg + ByteTrack + smoother -> latest-result slot
  intent.py      pure functions: pointing-cone scoring, held-object score, fallback when pointing at the camera
  focus.py       pure state machine IDLE -> CANDIDATE -> LOCKED -> RELEASING (about 5 frames to acquire, 15 to release)
  matte.py       alpha = max(person, focused object); mask shifted by tracker motion; EMA 0.6; feather; 200 ms fade
  compositor.py  blur at 1/4 resolution, upsample, alpha blend (becomes sv.BackgroundBlurAnnotator)
  overlay.py     debug layer: hand skeleton, ray and cone, boxes, state, fps
  sinks.py       VirtualCamSink / PreviewSink / VideoFileSink
  metrics.py     per-stage timers (p50/p95) and focus-event JSONL log
eval/    clips/  labels.yaml  run_eval.py  bench.py  make_sbs.py
tests/   test_intent.py  test_focus.py
scripts/ setup.ps1  check_env.py
```

**Threads:**
- **Capture thread:** reads frames and keeps the latest one.
- **Main loop (under 33 ms):** matte → hands → intent → focus → compositor → output.
- **Object worker:** runs detection. The main loop never waits for it.

**Intent rules:**
- **Held:** fingertip keypoints fall inside the object's box, expanded by 15%, for at least 5 frames.
- **Pointing:** the index finger is extended and the other fingers are curled. A ray runs from the index MCP joint through the tip.
  - Target: the object whose center is inside a 15–20° cone around the ray. Pick the nearest one, and never the person.
  - Fallback: when the ray is too short (pointing toward the camera), pick the object nearest the fingertip.
  - A dwell time is required before focus locks.

## Schedule

**Day 1, morning: risk checks, each with a decision point.**
1. **Install:** Python 3.11 from python.org (not the Microsoft Store), then `pip install inference mediapipe pyvirtualcam trackers supervision`, then import everything.
   - If the imports conflict: pin protobuf, numpy and opencv → use the Roboflow-only path → run MediaPipe in a separate process.
   - Allow at most 1 hour.
2. **Virtual camera:** pass webcam frames through to Zoom and to Meet.
3. **Benchmark (`bench.py`), then set the detector cadence from the result:**

   | RF-DETR time per frame | Plan |
   |---|---|
   | Under 120 ms | Run every 3 frames |
   | 120–300 ms | Run every 5 frames and lean on mask shifting |
   | Over 300 ms | Detection-only boxes with a feathered ellipse mask |

   With a GPU, SAM2 refines the mask when focus locks (a stretch goal).
4. **Start the Roboflow fine-tune now**, because it trains while we work: a class-agnostic `held_object` class built from Universe hand-holding datasets, trained as RF-DETR-Nano on Roboflow's hosted training.

**Day 1, afternoon: first working version.**
- Person blur goes out through the virtual camera.
- Held objects stay sharp.
- Check that it works live in Zoom.
- Evening: record the evaluation clips and a fallback demo video, then commit.

**Day 2: all features in.**
- Pointing.
- The full focus state machine and mask stability.
- Debug overlay and compare mode.
- Unit tests.
- `run_eval.py`, with thresholds tuned on half the clips and checked on the other half.

**Day 3, morning:** product extension (next section).

**Day 3, afternoon:**
- Final numbers and the side-by-side video.
- Slides and README.
- Rehearse 3 times, once with Wi-Fi off.
- **Code freeze around 4 pm.**

**Stretch goals, in order:**
1. Swap in the fine-tuned held-object model.
2. Workflow plugin block.
3. SAM2 edge refinement.
4. Open-vocabulary "keep the *plant* sharp" (YOLO-World or SAM3).
5. Several focused objects at once.

## Extending the product

1. **Do: a `supervision` `BackgroundBlurAnnotator`.**
   - It blurs everything *outside* the masks, with feathered edges and downscaling.
   - That fills a real gap: `BlurAnnotator` blurs inside detections, and `BackgroundOverlayAnnotator` only paints a solid colour.
   - SmartBlur uses it itself. Write tests and a docs example, then open a PR.
2. **Do (stretch): a fine-tuned held-object RF-DETR-Nano.**
   - This covers the whole platform loop: dataset → train → deploy (`version.deploy`) → run.
   - Compare it against plain COCO on clips of unusual objects, then publish it on Universe.
3. **Maybe:** a SmartBlur keep-sharp Workflow block, loaded as a `WORKFLOWS_PLUGINS` package.
4. **Mention only:** a virtual-camera sink for `InferencePipeline`.

## Demo controls

| Key | Action |
|---|---|
| `D` | Debug overlay: hand skeleton, pointing ray and cone, grey candidate boxes, green locked box with a dwell ring, fps |
| `C` | Side by side: normal blur on the left, SmartBlur on the right |
| `B` | SmartBlur on / off |
| `P` | Pause |
| `R` | Record |

## Evaluation

**Clips:** about 24, each 10–15 s.

| Group | Count | What it shows |
|---|---|---|
| Negatives | 8 | Talking with hands, touching face, typing, drinking, waving |
| Holding something up | 6 | Mug, phone, book, plus 3 objects COCO doesn't know |
| Pointing | 6 | Objects behind you; 2 of the clips point toward the camera |
| Hard cases | 4 | Two objects, putting an object down, partial occlusion |

**Metrics:**
- Rate of picking the correct target.
- Time to lock and time to release (p50/p95).
- False locks per minute on the negative clips.
- Flicker: 1 − mean mask IoU between consecutive frames.
- fps and per-stage milliseconds on the demo laptop.

**The slide:** one results table, one before/after GIF, and one honest failure case.

## Five-minute talk

| Time | Section | Content |
|---|---|---|
| 0:00–0:30 | Hook | A product held up in Zoom turns to mush. "Background blur doesn't know what you mean." |
| 0:30–2:00 | Live demo in Meet | Mug held up turns sharp. Mug put down blurs again. Pointing at an item on a shelf makes it sharp. Then `D`, then `C`. |
| 2:00–3:10 | How it works | Pipeline diagram, with each Roboflow piece named. |
| 3:10–4:10 | Results | Results table and one failure mode. |
| 4:10–5:00 | Extending Roboflow | The supervision PR, the Universe model, and next steps: open vocabulary, Workflow block, WebGPU, gaze. |

**Likely questions:**
- **Why MediaPipe?** Each frame has a fixed CPU budget. It sits behind an interface, and the Roboflow-only matte mode is there with measured fps.
- **Why not detect objects every frame?** Latency. Tracking and mask shifting cover the frames in between, and detection only runs while a hand is visible.
- **How do you avoid false triggers?** Dwell time, hysteresis and the gesture classifier, plus the measured false-lock rate.
- **What about objects COCO doesn't know?** The fine-tuned model, or open vocabulary.
- **Privacy?** Everything runs locally, and no API key is needed at runtime.
- **How would this ship?** As a native feature in Zoom or Meet, as an OS camera effect, or as an OBS plugin, ported to ONNX or WebGPU.
- **What did you cut?** Gaze (removed from `inference`, and a weak signal anyway) and the 100DOH detector (1–2 fps).

## Risks

| Risk | Mitigation |
|---|---|
| Live demo fails | Recorded side-by-side MP4 ready; second device already in the call; `--no-vcam` preview window; run `check_env.py` 10 minutes before; wired internet; OBS and Zoom camera conflicts checked |
| `inference` and `mediapipe` conflict | The fallback steps above, decided by noon on day 1 |
| CPU too slow | The cadence table above; render at 640x360 and scale up; blur at 1/4 resolution |
| Flicker or wrong object | Hysteresis, EMA and dwell time; thresholds tuned on recorded clips, not live |
| Fine-tune late or weak | Use demo props COCO already knows: cup, book, phone, bottle |
| Venue lighting | Rehearse in the room and use a front lamp |
| Scope creep | Code freeze on day 3 afternoon; anything unfinished goes on the "next steps" slide |
