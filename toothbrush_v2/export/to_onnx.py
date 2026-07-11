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
    p.add_argument("--img_size", type=int, default=224, choices=[224, 416])
    p.add_argument("--backbone", type=str, default="mobilenet", choices=["resnet", "mobilenet"])
    args = p.parse_args()
    if args.img_size == 416:
        args.backbone = "resnet"
    else:
        args.backbone = "mobilenet"
    model = ToothbrushDetector(backbone=args.backbone, pretrained=False, img_size=args.img_size)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    dummy = torch.randn(1, 3, args.img_size, args.img_size)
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
