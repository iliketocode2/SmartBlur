"""Find text (whiteboard writing, signs, labels) as pointing targets.

Whiteboard marker on this webcam is about 1 px wide at the 640x360 working resolution and
barely darker than the board. Edges, black-hat filtering, colour saturation, full-res local
contrast and flood-filling the board were all tried on a recorded clip and failed. A
trained text detector does find it: DocTR's DBNet outputs a per-pixel "text here"
probability map, which is exactly the mask we need. It is compiled with OpenVINO for the
Intel iGPU (19 ms per frame; RF-DETR uses the NPU), exported by
scripts/export_text_model.py.

Lines are grouped into paragraph regions, so pointing at writing sharpens the block of
writing, not a single word.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL = Path(__file__).resolve().parent.parent / "models" / "doctr_db_mnv3l_576x1024.onnx"
CACHE = MODEL.parent / "ov_cache"
IN_H, IN_W = 576, 1024
MEAN = np.array([0.798, 0.785, 0.772], np.float32)   # DocTR's normalisation
STD = np.array([0.264, 0.2749, 0.287], np.float32)


class TextFinder:
    def __init__(self, device: str = "GPU", threshold: float = 0.3) -> None:
        import openvino as ov

        if not MODEL.exists():
            raise FileNotFoundError(f"{MODEL.name} missing: run scripts/export_text_model.py")
        CACHE.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.device = device
        core = ov.Core()
        model = core.read_model(str(MODEL))
        # Fold resize, BGR->RGB and DocTR's normalisation into the compiled graph, so the
        # frame loop hands over raw uint8 camera frames (numpy preprocessing cost ~20 ms).
        from openvino.preprocess import ColorFormat, PrePostProcessor, ResizeAlgorithm

        ppp = PrePostProcessor(model)
        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC"))             .set_color_format(ColorFormat.BGR).set_spatial_dynamic_shape()
        ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB)             .resize(ResizeAlgorithm.RESIZE_LINEAR).mean((MEAN * 255).tolist()).scale((STD * 255).tolist())
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        self._compiled = core.compile_model(ppp.build(), device, {"CACHE_DIR": str(CACHE)})
        self._request = self._compiled.create_infer_request()

        self._busy = False

    @staticmethod
    def _preprocess(frame_bgr: np.ndarray) -> np.ndarray:
        """Raw uint8 BGR frame, batched. Resize/normalise happen inside the compiled model."""
        return np.ascontiguousarray(frame_bgr)[None]

    def _output_probability(self) -> np.ndarray:
        logits = self._request.get_output_tensor(0).data[0, 0]
        return 1.0 / (1.0 + np.exp(-logits))

    def probability(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Per-pixel text probability at IN_H x IN_W (blocking)."""
        self._request.infer({0: self._preprocess(frame_bgr)})
        return self._output_probability()

    # --- non-blocking use from the frame loop -------------------------------------------

    def submit(self, frame_bgr: np.ndarray) -> bool:
        """Start text detection on the GPU without waiting. False if one is already running."""
        if self._busy:
            return False
        self._request.start_async({0: self._preprocess(frame_bgr)})
        self._busy = True
        return True

    def poll(self, person_alpha: np.ndarray) -> np.ndarray | None:
        """Paragraph boxes if a submitted detection has finished, else None (never blocks)."""
        if not self._busy or not self._request.wait_for(0):
            return None
        self._busy = False
        h, w = person_alpha.shape
        logits = self._request.get_output_tensor(0).data[0, 0]
        # p > t  <=>  logit > log(t / (1 - t)): skip the sigmoid over 590k pixels
        text = (logits > np.log(self.threshold / (1.0 - self.threshold))).astype(np.uint8)
        text = cv2.resize(text, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return group_text(text, person_alpha)


def group_text(text: np.ndarray, person_alpha: np.ndarray, line_gap: tuple[int, int] = (25, 17),
               min_pixels: int = 12, person_pad: int = 15, pad: int = 4) -> np.ndarray:
    """Merge text pixels into paragraph boxes; ignore anything on the person (faces, watches)."""
    h, w = text.shape
    person = cv2.dilate((person_alpha > 0.3).astype(np.uint8), np.ones((person_pad, person_pad), np.uint8)) > 0
    mask = (text & ~person).astype(np.uint8)
    if not mask.any():
        return np.zeros((0, 4), np.float32)
    grouped = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, line_gap))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    counts = np.bincount(labels[mask > 0], minlength=n)   # text pixels per group, one pass
    gx, gy = line_gap[0] // 2, line_gap[1] // 2              # undo the grouping dilation
    boxes = []
    for k in range(1, n):
        if counts[k] < min_pixels:
            continue
        x, y, bw, bh = stats[k, :4]
        boxes.append([max(0, x + gx - pad), max(0, y + gy - pad),
                      min(w - 1, x + bw - 1 - gx + pad), min(h - 1, y + bh - 1 - gy + pad)])
    return np.array(boxes, np.float32).reshape(-1, 4)
