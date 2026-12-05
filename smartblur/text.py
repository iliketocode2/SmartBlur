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
        self._compiled = ov.Core().compile_model(str(MODEL), device, {"CACHE_DIR": str(CACHE)})
        self._request = self._compiled.create_infer_request()

    def probability(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Per-pixel text probability at IN_H x IN_W."""
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        logits = self._request.infer({0: x})[self._compiled.outputs[0]][0, 0]
        return 1.0 / (1.0 + np.exp(-logits))

    def find(self, frame_bgr: np.ndarray, person_alpha: np.ndarray) -> np.ndarray:
        """Paragraph-level text boxes (N, 4) xyxy at the person matte's (work) resolution."""
        h, w = person_alpha.shape
        prob = cv2.resize(self.probability(frame_bgr), (w, h), interpolation=cv2.INTER_LINEAR)
        return group_text(prob > self.threshold, person_alpha)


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
    boxes = []
    for k in range(1, n):
        comp = labels == k
        if int(mask[comp].sum()) < min_pixels:
            continue
        ys, xs = np.nonzero(comp & (mask > 0))
        boxes.append([max(0, xs.min() - pad), max(0, ys.min() - pad), min(w - 1, xs.max() + pad), min(h - 1, ys.max() + pad)])
    return np.array(boxes, np.float32).reshape(-1, 4)
