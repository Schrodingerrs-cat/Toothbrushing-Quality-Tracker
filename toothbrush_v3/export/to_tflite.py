"""
ONNX -> TFLite float32 via onnx2tf. Run from repo root:
  python export/to_tflite.py --onnx models/detector_mobilenet.onnx --output models/detector_mobilenet_tflite
  cp models/detector_mobilenet_tflite/detector_mobilenet_float32.tflite models/detector_mobilenet_float32.tflite
onnx2tf names output files as <onnx_stem>_float32.tflite. This script prints the exact cp command when done.
"""
import subprocess
import sys
from pathlib import Path
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, required=True, help="Input ONNX path")
    p.add_argument("--output", type=str, required=True, help="Output directory for TFLite")
    args = p.parse_args()
    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"Not found: {onnx_path}")
        return 1
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["onnx2tf", "-i", str(onnx_path), "-o", str(out_dir)], check=True)
        base = onnx_path.stem
        print(f"Done. Copy the float32 .tflite from the output folder, e.g.:")
        print(f"  cp {out_dir}/{base}_float32.tflite models/{base}_float32.tflite")
    except FileNotFoundError:
        print("onnx2tf not found. Install: pip install onnx2tf")
        print("Then run manually:")
        print(f"  onnx2tf -i {onnx_path} -o {out_dir}")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
