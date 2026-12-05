"""Run Roboflow `inference` ONNX models on Intel GPU/NPU through OpenVINO.

`inference` builds an onnxruntime session from provider *names* only, so the
OpenVINO execution provider always lands on the CPU device. On an Intel Core Ultra
laptop that leaves the Arc iGPU and NPU idle (measured on the dev laptop for
rfdetr-seg-nano: about 480 ms on CPU vs about 30 ms on the GPU).

`accelerate(model, "GPU")` keeps Roboflow's weights download, preprocessing and
postprocessing, and swaps only the session for an OpenVINO compiled model that
exposes the small part of the onnxruntime API `inference` calls.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "models" / "ov_cache"
DEVICES = ("CPU", "GPU", "NPU")


@dataclass
class _IOInfo:
    """Stand-in for onnxruntime.NodeArg (name, shape, type)."""

    name: str
    shape: list[Any]
    type: str = "tensor(float)"


class OpenVINOSession:
    """Implements `run`, `get_inputs`, `get_outputs` and `get_providers`, like an onnxruntime session."""

    def __init__(self, onnx_path: str | Path, device: str, onnx_session: Any) -> None:
        import openvino as ov

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.device = device
        self._compiled = ov.Core().compile_model(str(onnx_path), device, {"CACHE_DIR": str(CACHE_DIR)})
        self._request = self._compiled.create_infer_request()
        # Keep the original ONNX metadata: input names and output shapes are read by `inference`.
        self._inputs = [_IOInfo(i.name, list(i.shape), i.type) for i in onnx_session.get_inputs()]
        self._outputs = [_IOInfo(o.name, list(o.shape), o.type) for o in onnx_session.get_outputs()]

    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        inputs = {name: np.ascontiguousarray(arr, dtype=np.float32) for name, arr in feed.items()}
        result = self._request.infer(inputs)
        outs = [np.array(result[self._compiled.outputs[i]]) for i in range(len(self._outputs))]
        if output_names is None:
            return outs
        index = {o.name: i for i, o in enumerate(self._outputs)}
        return [outs[index[n]] for n in output_names]

    def get_inputs(self) -> list[_IOInfo]:
        return self._inputs

    def get_outputs(self) -> list[_IOInfo]:
        return self._outputs

    def get_providers(self) -> list[str]:
        return [f"OpenVINO-{self.device}"]


def available_devices() -> list[str]:
    try:
        import openvino as ov

        return list(ov.Core().available_devices)
    except Exception:  # noqa: BLE001 - OpenVINO missing or no drivers
        return []


def accelerate(model: Any, device: str) -> str:
    """Swap `model.onnx_session` for an OpenVINO one on `device`. Returns the device actually used.

    `device="CPU-ORT"` leaves the model untouched. Falls back to the original session on error.
    """
    device = device.upper()
    if device == "CPU-ORT":
        return device
    if device not in DEVICES:
        raise ValueError(f"device must be one of CPU-ORT, {', '.join(DEVICES)}")
    try:
        path = model.cache_file(model.weights_file)
        model.onnx_session = OpenVINOSession(path, device, model.onnx_session)
        return f"OpenVINO-{device}"
    except Exception as e:  # noqa: BLE001 - keep the demo running on CPU
        log.warning("OpenVINO %s unavailable (%s); staying on onnxruntime CPU", device, e)
        return "CPU-ORT"
