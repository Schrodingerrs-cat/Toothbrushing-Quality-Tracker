"""
TFLite float32 -> TFLite INT8 with representative dataset.
Requires tensorflow (or full tflite package) for converter.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
import cv2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rep_dataset_gen(image_dir, img_size, num_samples=100):
    img_dir = Path(image_dir)
    paths = list(img_dir.glob("*.jpg"))[:num_samples] + list(img_dir.glob("*.png"))[:num_samples]
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = cv2.resize(img, (img_size, img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        # SavedModel from onnx2tf expects NHWC: (batch, H, W, C)
        yield [np.expand_dims(x.astype(np.float32), 0)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="SavedModel directory (from onnx2tf) or float32 .tflite path")
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--calibration_images", type=str, required=True)
    p.add_argument("--num_calibration", type=int, default=100)
    p.add_argument("--img_size", type=int, default=224)
    args = p.parse_args()
    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow required for TFLite INT8: pip install tensorflow")
        return 1
    model_path = Path(args.model)
    if model_path.is_dir() and (model_path / "saved_model.pb").exists():
        converter = tf.lite.TFLiteConverter.from_saved_model(str(model_path))
    elif model_path.suffix == ".tflite":
        print("INT8 from .tflite: use SavedModel from onnx2tf first, then --model path/to/saved_model_dir")
        return 1
    else:
        print("--model must be a SavedModel directory (contains saved_model.pb)")
        return 1
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: rep_dataset_gen(args.calibration_images, args.img_size, args.num_calibration)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    tflite_model = converter.convert()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(tflite_model)
    print(f"INT8 TFLite saved to {args.output}")
    return 0


if __name__ == "__main__":
    exit(main())
