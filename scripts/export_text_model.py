"""Export DocTR's text detector (DBNet, MobileNetV3-large) to ONNX for OpenVINO.

SmartBlur runs this model on the Intel iGPU while someone is pointing, to find whiteboard
writing and other text that edge detection can't resolve. PyTorch on the CPU took
0.45-5 s per frame on the dev laptop; the OpenVINO GPU build takes about 19 ms.

    python scripts/export_text_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "doctr_db_mnv3l_576x1024.onnx"
H, W = 576, 1024   # 16:9, matches the 1280x720 camera; the network is fully convolutional


def main() -> int:
    if OUT.exists():
        print(f"ok      {OUT.name} (cached)")
        return 0
    import torch
    from doctr.models import db_mobilenet_v3_large

    model = db_mobilenet_v3_large(pretrained=True, exportable=True).eval()
    OUT.parent.mkdir(exist_ok=True)
    torch.onnx.export(model, torch.rand(1, 3, H, W), str(OUT), input_names=["input"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    print(f"ok      {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
