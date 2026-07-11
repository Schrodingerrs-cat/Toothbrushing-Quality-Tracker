"""
Benchmark all model variants: FPS + accuracy. Run on laptop or Pi.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import argparse
import numpy as np
import cv2

# Reuse evaluate logic for metrics and preprocess
from training.evaluate import (
    run_onnx,
    run_tflite,
    compute_metrics,
    preprocess,
)


def benchmark_onnx(model_path, image_paths, ann_dir, img_size, conf_thresh, iou_thresh, warmup=5, repeat=3):
    import onnxruntime as ort
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    # Warmup
    x = preprocess(cv2.imread(str(image_paths[0])), img_size)
    x = np.expand_dims(x, 0)
    for _ in range(warmup):
        sess.run(None, {in_name: x})
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for ip in image_paths:
            img = cv2.imread(str(ip))
            if img is None:
                continue
            x = preprocess(img, img_size)
            sess.run(None, {in_name: np.expand_dims(x, 0)})
        times.append((time.perf_counter() - t0) * 1000 / len(image_paths))
    preds, gts, _ = run_onnx(model_path, image_paths, ann_dir, img_size, conf_thresh, iou_thresh)
    metrics = compute_metrics(preds, gts, conf_thresh, iou_thresh)
    return metrics, np.mean(times)
    

def benchmark_tflite(model_path, image_paths, ann_dir, img_size, conf_thresh, iou_thresh, warmup=5, repeat=3):
    try:
        import tflite_runtime.interpreter as tflite
    except ImportError:
        tflite = None
    # tflite_runtime wheels are often built against NumPy 1.x and will crash on NumPy 2.x.
    # If we're on NumPy 2.x, skip tflite_runtime entirely and use LiteRT instead.
    try:
        np_major = int(str(np.__version__).split(".", 1)[0])
        if np_major >= 2:
            tflite = None
    except Exception:
        pass
    try:
        from ai_edge_litert import interpreter as litert_interpreter
    except ImportError:
        litert_interpreter = None
    # Match the robust TFLite path used in tracking/detector.py:
    # load in-memory and disable delegates (XNNPACK can fail on some CPUs/models)
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    interp = None
    last_err = None
    if tflite is not None:
        try:
            interp = tflite.Interpreter(
                model_content=model_bytes,
                experimental_delegates=[],
            )
        except Exception as e:
            last_err = e
            interp = None
    if interp is None and litert_interpreter is not None:
        try:
            interp = litert_interpreter.Interpreter(
                model_content=model_bytes,
                experimental_delegates=[],
                experimental_op_resolver_type=litert_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
        except Exception as e:
            last_err = e
            interp = None
    if interp is None:
        raise RuntimeError(f"Failed to create a TFLite interpreter. Last error: {last_err}")
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    inp_idx = inp["index"]
    out_idx = interp.get_output_details()[0]["index"]
    in_shape = inp.get("shape", None)
    expects_nhwc = bool(in_shape is not None and len(in_shape) == 4 and int(in_shape[1]) == img_size and int(in_shape[-1]) in (1, 3))
    in_dtype = inp.get("dtype", np.float32)
    in_scale, in_zero = inp.get("quantization", (0.0, 0))

    def _to_tflite_input(x_nchw: np.ndarray) -> np.ndarray:
        x = np.expand_dims(x_nchw, 0)  # (1,3,H,W)
        if expects_nhwc:
            x = np.transpose(x, (0, 2, 3, 1))  # (1,H,W,3)
        if np.dtype(in_dtype) == np.int8:
            if in_scale is None or in_scale == 0:
                raise ValueError("INT8 TFLite input has invalid quantization scale=0")
            x = np.round(x / float(in_scale) + int(in_zero)).astype(np.int8)
            return np.clip(x, -128, 127)
        if np.dtype(in_dtype) == np.uint8:
            if in_scale is None or in_scale == 0:
                raise ValueError("UINT8 TFLite input has invalid quantization scale=0")
            x = np.round(x / float(in_scale) + int(in_zero)).astype(np.uint8)
            return np.clip(x, 0, 255)
        return x.astype(np.float32)

    x = preprocess(cv2.imread(str(image_paths[0])), img_size)
    x = _to_tflite_input(x)
    for _ in range(warmup):
        interp.set_tensor(inp_idx, x)
        interp.invoke()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for ip in image_paths:
            img = cv2.imread(str(ip))
            if img is None:
                continue
            x = preprocess(img, img_size)
            interp.set_tensor(inp_idx, _to_tflite_input(x))
            interp.invoke()
        times.append((time.perf_counter() - t0) * 1000 / len(image_paths))
    preds, gts, _ = run_tflite(model_path, image_paths, ann_dir, img_size, conf_thresh, iou_thresh)
    metrics = compute_metrics(preds, gts, conf_thresh, iou_thresh)
    return metrics, np.mean(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_images", type=str, required=True)
    p.add_argument("--test_annotations", type=str, required=True)
    p.add_argument("--models", type=str, default=None, help="Directory of .onnx/.tflite or single file")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--conf_threshold", type=float, default=0.5)
    p.add_argument("--iou_threshold", type=float, default=0.5)
    args = p.parse_args()
    img_dir = Path(args.test_images)
    image_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))[:200]
    if not image_paths:
        print("No images found")
        return 1
    if args.models:
        model_paths = list(Path(args.models).glob("*.onnx")) + list(Path(args.models).glob("*.tflite"))
        if not model_paths and Path(args.models).is_file():
            model_paths = [Path(args.models)]
    else:
        print("Provide --models DIR or path to one model")
        return 1
    print(f"Benchmarking {len(model_paths)} model(s) on {len(image_paths)} images")
    print("-" * 60)
    for mp in model_paths:
        suffix = mp.suffix.lower()
        try:
            if suffix == ".onnx":
                metrics, avg_ms = benchmark_onnx(
                    str(mp), image_paths, args.test_annotations,
                    args.img_size, args.conf_threshold, args.iou_threshold,
                )
            else:
                metrics, avg_ms = benchmark_tflite(
                    str(mp), image_paths, args.test_annotations,
                    args.img_size, args.conf_threshold, args.iou_threshold,
                )
            fps = 1000.0 / avg_ms
            print(f"{mp.name}")
            print(f"  F1={metrics['f1']:.3f}  Precision={metrics['precision']:.3f}  Recall={metrics['recall']:.3f}  IoU={metrics['avg_iou']:.3f}")
            print(f"  Inference: {avg_ms:.1f} ms  ~{fps:.1f} FPS")
            print()
        except Exception as e:
            print(f"{mp.name}: ERROR {e}")
    return 0


if __name__ == "__main__":
    exit(main())
