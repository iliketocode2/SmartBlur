<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" width="880" alt="SmartBlur: background blur that knows what you mean. Illustration of a video call where the room is blurred but the person and the card they hold up are sharp.">
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/windows/"><img src="https://img.shields.io/badge/python-3.13-1e8e3e?style=flat-square" alt="Python 3.13"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/platform-Windows%2011-1e8e3e?style=flat-square" alt="Platform: Windows 11"></a>
  <a href="https://github.com/roboflow/inference"><img src="https://img.shields.io/badge/Roboflow-inference%20%C2%B7%20supervision%20%C2%B7%20trackers-1e8e3e?style=flat-square" alt="Built with Roboflow inference, supervision and trackers"></a>
</p>

<p align="center">
  <b><a href="#see-it">See it</a></b> ·
  <b><a href="#quickstart">Quickstart</a></b> ·
  <b><a href="#how-it-works">How it works</a></b> ·
  <b><a href="#results">Results</a></b> ·
  <b><a href="#extending-roboflow">Extending Roboflow</a></b>
</p>

---

Background blur on Zoom and Meet keeps **you** sharp and blurs everything else, including the thing you're holding up to show people. SmartBlur decides what to keep sharp from **what you're doing**: hold an object up, or **point** at something behind you (an object or writing on a whiteboard), and it stays sharp until you put it down. It runs locally on a laptop and reaches Zoom, or any app that accepts a webcam, through the OBS Virtual Camera.

> [!NOTE]
> SmartBlur is a prototype, built in about three days for Roboflow's "Build with Roboflow" exercise. It has been tested on one Windows 11 laptop (Intel Core Ultra 9 288V), by one person, in three rooms. The numbers below are measured, but the test set is small.

## Contents

- [Why](#why)
- [See it](#see-it)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [Replay and evaluation](#replay-and-evaluation)
- [Results](#results)
- [Limitations](#limitations)
- [Extending Roboflow](#extending-roboflow)
- [Repository map](#repository-map)

## Why

| On a call today | With SmartBlur |
|---|---|
| You hold up a product, a sketch or a book, and it's blurred with the background. | Hand on the object, or the object touching you and moving: it stays sharp, then blurs again when you put it down. |
| You point at something behind you, and nobody can see it. | A ray from your index finger picks the object or the patch of writing you're pointing at. |
| Jackets on a hook, a chair or a poster that "looks like a person" stays sharp. | The person mask is checked against Roboflow's RF-DETR mask of *you*, so look-alikes blur. |

## See it

Each image is one frame of the built-in side-by-side mode (`--compare`): the left half is a standard person-only blur, which is what Zoom and Meet do; the right half is SmartBlur.

<p align="center">
  <img src="assets/demo-held.jpg" width="880" alt="Side-by-side frame. Left, standard blur: the circuit board the user holds up next to their face is blurred. Right, SmartBlur: the board is sharp, captioned 'holding something up'.">
</p>
<p align="center"><sub>Holding something up. The detector calls things the wrong name surprisingly often (a sharpie was a "knife"), so captions describe the gesture, not the class.</sub></p>

<p align="center">
  <img src="assets/demo-pointing.jpg" width="880" alt="Side-by-side frame. Left, standard blur: the sign on the whiteboard the user points at is blurred. Right, SmartBlur: the sign is sharp, captioned 'pointing at something'.">
</p>
<p align="center"><sub>Pointing at a sign on the whiteboard behind.</sub></p>

<p align="center">
  <img src="assets/demo-jackets.jpg" width="880" alt="Side-by-side frame. Left, standard blur: jackets hanging next to the user stay sharp because the person segmenter thinks they are part of a person. Right, SmartBlur: the jackets are blurred.">
</p>
<p align="center"><sub>Look-alikes. The standard person segmenter keeps the jackets on the left sharp; SmartBlur blurs them.</sub></p>

## Quickstart

**You need:** Windows 11, Python 3.13 from [python.org](https://www.python.org/downloads/windows/) (not the Microsoft Store; 3.11 and 3.12 may work but are untested), a webcam, and [OBS Studio](https://obsproject.com/) 28 or later installed (it provides the virtual camera; it doesn't need to be running). No GPU or Roboflow API key is needed.

```powershell
winget install OBSProject.OBSStudio            # if OBS isn't installed yet
git clone https://github.com/iliketocode2/SmartBlur.git
cd SmartBlur
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`setup.ps1` builds `.venv` from your python.org interpreter, installs `requirements.txt`, downloads the MediaPipe models, exports the text detector to ONNX, and runs `scripts/check_env.py`, which checks the imports, the models, the webcam, the OpenVINO devices and the virtual camera.

```powershell
.\.venv\Scripts\python.exe -m smartblur --compare
```

That opens a preview window and starts sending video to **OBS Virtual Camera**. In Zoom (tested) or another call app, pick *OBS Virtual Camera* as the camera, and turn the app's own background blur and effects **off** (SmartBlur replaces them).

| Key (preview window focused) | Action |
|---|---|
| `C` | Side by side: standard blur on the left, SmartBlur on the right |
| `D` | Debug overlay: hands, pointing ray and cone, candidate and locked objects, stage timings |
| `B` | SmartBlur on / off (off = standard person-only blur) |
| `Q` or `Esc` | Quit |

> [!TIP]
> Smart App Control can block unsigned Python builds, including the ones `uv` downloads. That's why `setup.ps1` builds the environment from a python.org install.

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
    <img src="assets/pipeline-light.svg" width="880" alt="SmartBlur pipeline. Each webcam frame goes to four models: MediaPipe hands, a DocTR text detector while pointing, Roboflow RF-DETR-Seg with ByteTrack, and the MediaPipe person matte. Intent rules pick a held or pointed-at target; a focus state machine locks and releases it. The matte is the person, gated to RF-DETR's mask of the user, plus the focused object's mask; it drives the blur sent to the OBS Virtual Camera.">
  </picture>
</p>

Every frame, MediaPipe gives a person matte and hand landmarks. In a separate thread, **RF-DETR-Seg-Nano**, run through Roboflow's `inference` package and tracked with ByteTrack from `trackers`, finds objects and people with instance masks, up to 12 times a second; the main loop uses the latest result and never waits for it.

- **Held:** an object counts as held when your hand landmarks are on its box, or when it touches your silhouette (or the frame edge) *and* is moving. Once locked, touching you or the frame edge is enough to keep it.
- **Pointing:** a ray from your index finger (or little finger) picks the nearest object inside an 18° cone. When there's no object, it picks a region instead: edge blobs, or writing found by a DocTR text detector that runs on the iGPU only while you point.
- **Focus:** a candidate locks after 3 frames and releases after about 25 frames without support (faster once you stop pointing), and the mask fades over 0.2 s, so it doesn't flicker.
- **Matte:** the person matte is multiplied by a *user gate* (RF-DETR's mask of you, weaker person masks that touch your hands, and your hands), then combined with the focused object's mask. The background is blurred at ¼ resolution and blended back.

All of the models run locally. RF-DETR runs on the Intel NPU or iGPU: `smartblur/accel.py` compiles Roboflow's ONNX model with OpenVINO directly and keeps `inference`'s own pre- and post-processing, because `inference` can't choose an OpenVINO device on its own (see [Extending Roboflow](#extending-roboflow)).

Every threshold lives in [`smartblur/config.py`](smartblur/config.py) and can be changed from the command line, for example `--set point_cone_deg=25`.

## Replay and evaluation

SmartBlur can record the raw camera feed and replay it deterministically, which is how every number below was measured.

```powershell
# record a raw clip (and the per-frame log the labels are timed against)
.\.venv\Scripts\python.exe -m smartblur --record-raw recordings\clip.mp4 --log recordings\clip.jsonl

# replay it: every frame, detector inline at the live rate, no camera or preview
.\.venv\Scripts\python.exe -m smartblur --source recordings\clip.mp4 --sync --det-ratio 0.68 --no-vcam --no-preview --log out.jsonl

# score held-object focus against hand labels
.\.venv\Scripts\python.exe eval\score_clip.py eval\labels\held_test.json out.jsonl

# unit tests, and a per-stage latency benchmark
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe eval\bench.py
```

`--det-ratio 0.68` runs the detector on 68% of frames, matching the live ratio (a 12 Hz detector against a ~17 fps loop), so replays behave like the live app.

## Results

| Test | Measure | Result |
|---|:---:|:---:|
| Holding up 5 objects, ~1 min (`held_test`) | Frames locked while holding (recall) | **93.4%** |
| | Frames locked while *not* holding (false lock) | 12.8% |
| Pointing at objects and a whiteboard (`point_test1`, `point_test3`) | Frames locked while pointing | 83% / 82% |
| Live, on the test laptop | Frames per second, end to end | about 19–22 |
| RF-DETR-Seg-Nano, one frame | OpenVINO NPU / iGPU vs stock ONNX Runtime CPU | 40 / 42 ms vs 360–2,600 ms |

<sub>Recall and false lock come from `eval/score_clip.py` against the hand labels in `eval/labels/held_test.json`, with 0.75 s ignored around each label boundary. "Locked while pointing" counts frames with a pointing gesture where something is locked; it does not check that it's the *right* thing. The clips themselves aren't in the repository, because they show the author and their rooms.</sub>

## Limitations

- **False triggers are not measured yet.** There's no clip of natural talking-with-hands to measure how often something locks by mistake.
- **Small test set:** one person, one laptop, three rooms, a handful of clips. Thresholds were tuned on the same clips they're scored on, apart from one held-out clip that was later lost.
- **Class names are unreliable.** RF-DETR is a COCO model, so a sharpie can be a "knife" and a phone a "remote". SmartBlur doesn't depend on the name, but an unusual object that isn't detected at all can't be kept sharp.
- **Windows and OBS only.** The virtual camera route should work on macOS, but it hasn't been tried.
- **About 20 fps,** below the 30 fps camera rate, on an Intel Core Ultra 9 laptop with no discrete GPU.

## Extending Roboflow

**`sv.BackgroundBlurAnnotator` for `supervision`.** SmartBlur's compositor is the inverse of `supervision`'s `BlurAnnotator`: it keeps the detections sharp and blurs everything else. That annotator doesn't exist yet, so I wrote it, with an optional feathered edge, a fallback that works without OpenCV, tests in `supervision`'s own suites, and docs. It's proposed upstream.

```python
import supervision as sv

background_blur_annotator = sv.BackgroundBlurAnnotator(feather=6)
annotated_image = background_blur_annotator.annotate(scene=image.copy(), detections=detections)
```

**Running `inference` on Intel NPUs and iGPUs.** `inference` hands ONNX Runtime a list of provider names but no device option, so its OpenVINO provider always runs on the CPU. `smartblur/accel.py` compiles the same model with OpenVINO for the NPU or iGPU and keeps Roboflow's pre- and post-processing; outputs match the CPU path (same classes, confidence within 0.01, mask area within 0.6%) in 40–42 ms a frame, against 360–2,600 ms for stock ONNX Runtime on the CPU of this laptop.

## Repository map

| Path | What's there |
|---|---|
| [`smartblur/__main__.py`](smartblur/__main__.py) | The app and command line: capture → models → intent → focus → matte → blur → virtual camera |
| [`smartblur/intent.py`](smartblur/intent.py) | Held-object cues and the pointing ray and cone (pure functions) |
| [`smartblur/focus.py`](smartblur/focus.py) | Lock / release state machine |
| [`smartblur/person.py`](smartblur/person.py) | MediaPipe person matte, passer-by removal and the user gate |
| [`smartblur/objects.py`](smartblur/objects.py) | RF-DETR-Seg worker thread with ByteTrack |
| [`smartblur/accel.py`](smartblur/accel.py) | OpenVINO NPU / iGPU acceleration for `inference` models |
| [`smartblur/regions.py`](smartblur/regions.py), [`text.py`](smartblur/text.py) | Pointing targets that aren't objects: edge blobs and writing |
| [`smartblur/compare.py`](smartblur/compare.py) | The side-by-side demo frame |
| [`smartblur/config.py`](smartblur/config.py) | Every threshold, in one dataclass |
| [`eval/`](eval) | Benchmark, clip scoring, and hand labels |
| [`scripts/`](scripts) | Setup, model downloads, environment check, virtual camera test |
| [`tests/`](tests) | Unit tests (`pytest`) |
| [`assets/`](assets) | README images; `readme-art.mjs` draws the banner and diagram |
