"""
ONNX float -> ONNX INT8 (static quantization) with representative dataset.
Requires: onnxruntime with quantization support.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np

try:
    from onnxruntime.quantization import quantize_static, CalibrationDataReader
    HAS_QUANT = True
except ImportError:
    HAS_QUANT = False

import cv2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img_path, size):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.resize(img, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return np.expand_dims(x.astype(np.float32), 0)


class CalibrationReader(CalibrationDataReader):
    def __init__(self, image_dir, img_size, limit=100):
        self.image_dir = Path(image_dir)
        self.img_size = img_size
        self.limit = limit
        self.paths = list(self.image_dir.glob("*.jpg"))[:limit] + list(self.image_dir.glob("*.png"))[:limit]
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.paths):
            return None
        x = preprocess(self.paths[self.idx], self.img_size)
        self.idx += 1
        return {"input": x} if x is not None else self.get_next()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="Float ONNX path")
    p.add_argument("--output", type=str, required=True, help="Output INT8 ONNX path")
    p.add_argument("--calibration_images", type=str, required=True)
    p.add_argument("--num_calibration", type=int, default=100)
    p.add_argument("--img_size", type=int, default=224)
    args = p.parse_args()
    if not HAS_QUANT:
        print("onnxruntime quantization not available. Install: pip install onnxruntime")
        return 1
    dr = CalibrationReader(args.calibration_images, args.img_size, limit=args.num_calibration)
    quantize_static(args.model, args.output, dr, per_channel=False)
    print(f"Quantized ONNX saved to {args.output}")
    return 0


if __name__ == "__main__":
    exit(main())
