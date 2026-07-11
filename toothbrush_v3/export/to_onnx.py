"""
PyTorch -> ONNX export. Same as current pipeline.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import argparse
from training.model import ToothbrushDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--img_size", type=int, default=None, choices=[160, 224, 416],
                   help="Override img_size (auto-detected from checkpoint if omitted)")
    p.add_argument("--backbone", type=str, default=None, choices=["resnet", "mobilenet"],
                   help="Override backbone (auto-detected from checkpoint if omitted)")
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    # Auto-detect from checkpoint metadata
    img_size = args.img_size or ckpt.get("img_size", 224)
    backbone = args.backbone or ckpt.get("backbone", "mobilenet")
    if img_size == 416:
        backbone = "resnet"
    print(f"Using backbone={backbone}, img_size={img_size}")
    model = ToothbrushDetector(backbone=backbone, pretrained=False, img_size=img_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(out_path),
        export_params=True, opset_version=11, do_constant_folding=True,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    print(f"Exported to {out_path}")


if __name__ == "__main__":
    main()
