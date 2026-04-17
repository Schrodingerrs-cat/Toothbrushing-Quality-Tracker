#!/usr/bin/env python3
"""
INT8 quantize the hand-gesture ONNX models for Pi Zero 2W.

Writes a quantized copy alongside each original with an `_int8.onnx` suffix.
Originals are never touched. Run on the laptop (has onnxruntime with the
`quantization` submodule); copy only the `_int8.onnx` files to the Pi.

Two modes:

    python tools/quantize_onnx.py --mode dynamic
        Dynamic quantization — weights INT8, activations quantized at runtime.
        No calibration data needed. Safe, lossless-ish for matmul/LSTM heavy
        models (keypoint, point-history). Modest speedup on CNN models
        (palm / hand-landmark) since convs stay FP32 in dynamic mode.

    python tools/quantize_onnx.py --mode static --images <dir>
        Static quantization — weights AND activations INT8 (convs included).
        Needs a directory of representative input images for calibration.
        Best speedup on ARM for palm + hand-landmark. Small accuracy drop.

Pick the target models with --targets (default: all four).
"""

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "palm":        ROOT / "model" / "palm_detection"          / "palm_detection_full_inf_post_192x192.onnx",
    "landmark":    ROOT / "model" / "hand_landmark"           / "hand_landmark_sparse_Nx3x224x224.onnx",
    "keypoint":    ROOT / "model" / "keypoint_classifier"     / "keypoint_classifier.onnx",
    "pointhist":   ROOT / "model" / "point_history_classifier"/ "point_history_classifier_lstm.onnx",
    "toothbrush":  ROOT / "models" / "detector_v3_lowlight_160.onnx",
}


def quantized_path(src: Path) -> Path:
    return src.with_name(src.stem + "_int8.onnx")


def do_dynamic(src: Path, dst: Path, op_types=None) -> None:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    # ARM CPU in onnxruntime <= 1.19 has no kernel for ConvInteger, so we
    # restrict dynamic quantization to MatMul/Gemm by default. Conv layers
    # stay FP32 (real speedup on CNNs requires static quantization).
    if op_types is None:
        op_types = ["MatMul", "Gemm"]
    print(f"  [dynamic] {src.name} -> {dst.name}  ops={op_types}")
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        per_channel=False,
        op_types_to_quantize=op_types,
    )


class _ImageCalibReader:
    """Yields dicts of {input_name: np.ndarray} for ORT's static calibrator.

    Reads a directory of images, resizes to the model's first input shape,
    and feeds them as NCHW float32 (normalized [0,1]). Works for palm
    (192x192) and landmark (224x224) — MediaPipe-style CNNs that accept a
    single 1x3xHxW float tensor.
    """

    def __init__(self, image_dir: Path, input_shape: List[int], input_name: str, limit: int = 128):
        import cv2
        self.cv2 = cv2
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in exts)[:limit]
        if not self.files:
            raise RuntimeError(f"no images found under {image_dir}")
        # [N, 3, H, W] — N may be a symbolic "N"; default to 1.
        _, c, h, w = input_shape
        self.c = c if isinstance(c, int) else 3
        self.h = h if isinstance(h, int) else 224
        self.w = w if isinstance(w, int) else 224
        self.input_name = input_name
        self._i = 0

    def get_next(self):
        if self._i >= len(self.files):
            return None
        p = self.files[self._i]
        self._i += 1
        img = self.cv2.imread(str(p))
        if img is None:
            return self.get_next()
        img = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB)
        img = self.cv2.resize(img, (self.w, self.h))
        arr = img.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
        return {self.input_name: arr}

    def rewind(self):
        self._i = 0


def do_static(src: Path, dst: Path, image_dir: Path) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import (
        quantize_static, QuantType, QuantFormat, CalibrationDataReader,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    # ORT static quantization needs shape-inferred / preprocessed ONNX.
    pre_path = src.with_name(src.stem + "_preproc.onnx")
    print(f"  [static] preprocess -> {pre_path.name}")
    quant_pre_process(str(src), str(pre_path), skip_symbolic_shape=False)

    sess = ort.InferenceSession(str(pre_path), providers=["CPUExecutionProvider"])
    input_meta = sess.get_inputs()[0]

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self.inner = _ImageCalibReader(
                image_dir=image_dir,
                input_shape=input_meta.shape,
                input_name=input_meta.name,
            )
        def get_next(self):
            return self.inner.get_next()
        def rewind(self):
            self.inner.rewind()

    # QOperator format + uint8 activations -> QLinearConv, which the ARM
    # CPU provider implements (ConvInteger from dynamic mode does not).
    print(f"  [static] calibrate + quantize -> {dst.name}")
    quantize_static(
        model_input=str(pre_path),
        model_output=str(dst),
        calibration_data_reader=_Reader(),
        quant_format=QuantFormat.QOperator,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        per_channel=True,
    )
    pre_path.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--targets", nargs="+", default=list(MODELS.keys()),
                    choices=list(MODELS.keys()))
    ap.add_argument("--images", type=str, default=None,
                    help="Dir of calibration images (required for --mode static).")
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing *_int8.onnx.")
    args = ap.parse_args()

    if args.mode == "static" and not args.images:
        ap.error("--mode static requires --images <dir>")

    img_dir = Path(args.images).expanduser().resolve() if args.images else None
    if img_dir and not img_dir.is_dir():
        ap.error(f"--images dir not found: {img_dir}")

    for key in args.targets:
        src = MODELS[key]
        if not src.is_file():
            print(f"[skip] {key}: not found at {src}")
            continue
        dst = quantized_path(src)
        if dst.exists() and not args.force:
            print(f"[skip] {key}: {dst.name} already exists (use --force to overwrite)")
            continue
        print(f"[{key}] {src.name} ({src.stat().st_size/1e6:.1f} MB)")
        try:
            if args.mode == "dynamic":
                do_dynamic(src, dst)
            else:
                do_static(src, dst, img_dir)
            print(f"        -> {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
        except Exception as e:
            print(f"        FAILED: {e}")
            sys.exit(1)

    print("\nDone. Originals untouched. Copy *_int8.onnx to the Pi and pass:")
    print("    --palm-model   model/palm_detection/palm_detection_full_inf_post_192x192_int8.onnx")
    print("    --landmark-model model/hand_landmark/hand_landmark_sparse_Nx3x224x224_int8.onnx")


if __name__ == "__main__":
    main()
