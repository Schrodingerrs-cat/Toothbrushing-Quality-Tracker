"""
Evaluate .pth, .onnx, or .tflite on test set. Reports Precision, Recall, F1, IoU, inference time.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time
import argparse
import numpy as np

# Optional deps
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
try:
    import tflite_runtime.interpreter as tflite
    HAS_TFLITE = True
except ImportError:
    tflite = None
    HAS_TFLITE = False
else:
    # tflite_runtime wheels are often built against NumPy 1.x and will crash on NumPy 2.x.
    # If we're on NumPy 2.x, skip tflite_runtime entirely and use LiteRT instead.
    try:
        _np_major = int(str(np.__version__).split(".", 1)[0])
        if _np_major >= 2:
            tflite = None
            HAS_TFLITE = False
    except Exception:
        pass

# Optional: LiteRT interpreter (recommended replacement for tf.lite.Interpreter)
try:
    from ai_edge_litert import interpreter as litert_interpreter
    HAS_LITERT = True
except ImportError:
    litert_interpreter = None
    HAS_LITERT = False

import cv2

# Add parent for dataset
from training.dataset import ToothbrushDataset, collate_fn
from torch.utils.data import DataLoader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img, size):
    img = cv2.resize(img, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return x.astype(np.float32)


def iou_box(b1, b2):
    def corners(b):
        x, y, w, h = b[0], b[1], b[2], b[3]
        return x - w/2, y - h/2, x + w/2, y + h/2
    x11, y11, x12, y12 = corners(b1)
    x21, y21, x22, y22 = corners(b2)
    xi1, yi1 = max(x11, x21), max(y11, y21)
    xi2, yi2 = min(x12, x22), min(y12, y22)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = (x12 - x11) * (y12 - y11)
    a2 = (x22 - x21) * (y22 - y21)
    return inter / (a1 + a2 - inter + 1e-6)


def _infer_backbone_and_img_size_from_state_dict(state_dict):
    """
    Infer backbone/img_size from checkpoint tensor shapes.

    The first head Linear has shape (128, feat_dim) where feat_dim is:
    - 512 for ResNet18
    - 576 for MobileNetV3-Small
    """
    # Expected key: head.2.weight (AdaptiveAvgPool, Flatten, Linear)
    w = None
    if isinstance(state_dict, dict):
        if "head.2.weight" in state_dict:
            w = state_dict["head.2.weight"]
        else:
            for k, v in state_dict.items():
                if k.endswith("head.2.weight"):
                    w = v
                    break
    if w is None or not hasattr(w, "shape") or len(w.shape) != 2:
        return None, None
    feat_dim = int(w.shape[1])
    if feat_dim == 512:
        return "resnet", 416
    if feat_dim == 576:
        return "mobilenet", 224  # Could also be 160; caller may override
    return None, None


def run_pth(state_dict, test_loader, device, img_size, conf_thresh, iou_thresh):
    from training.model import ToothbrushDetector
    if img_size in (224, 160):
        backbone = "mobilenet"
    elif img_size == 416:
        backbone = "resnet"
    else:
        raise ValueError(f"Unsupported img_size={img_size}. Use 160/224 (mobilenet) or 416 (resnet).")
    model = ToothbrushDetector(backbone=backbone, pretrained=False, img_size=img_size)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    times = []
    all_preds, all_gts = [], []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            t0 = time.perf_counter()
            pred = model(images)
            times.append((time.perf_counter() - t0) / images.size(0))
            for i in range(pred.size(0)):
                p = pred[i].cpu().numpy()
                all_preds.append((p[:4], float(p[4])))
                t = targets[i]
                if t.get("has_object") and t["boxes"].numel() >= 4:
                    all_gts.append(t["boxes"][0].numpy())
                else:
                    all_gts.append(None)
    return all_preds, all_gts, np.mean(times) * 1000


def run_onnx(model_path, image_paths, ann_dir, img_size, conf_thresh, iou_thresh):
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    times = []
    all_preds, all_gts = [], []
    for ip in image_paths:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        x = preprocess(img, img_size)
        x = np.expand_dims(x, 0)
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})
        times.append((time.perf_counter() - t0) * 1000)
        p = out[0][0]
        all_preds.append((p[:4], float(p[4])))
        ann_path = Path(ann_dir) / f"{Path(ip).stem}.txt"
        all_gts.append(load_gt_bbox(ann_path))
    return all_preds, all_gts, np.mean(times)


def run_tflite(model_path, image_paths, ann_dir, img_size, conf_thresh, iou_thresh):
    # Robust TFLite setup:
    # - load model into memory (avoids mmap edge cases)
    # - disable delegates (some delegates fail on some CPUs / models)
    # Prefer (1) tflite_runtime, else (2) LiteRT, else error.
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    interp = None
    last_err = None
    if HAS_TFLITE and tflite is not None:
        try:
            interp = tflite.Interpreter(
                model_content=model_bytes,
                experimental_delegates=[],
            )
        except Exception as e:
            last_err = e
            interp = None
    if interp is None and HAS_LITERT and litert_interpreter is not None:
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
    out_idx = interp.get_output_details()[0]["index"]
    # Determine expected layout / dtype from input tensor details
    in_shape = inp.get("shape", None)
    expects_nhwc = bool(in_shape is not None and len(in_shape) == 4 and int(in_shape[1]) == img_size and int(in_shape[-1]) in (1, 3))
    in_dtype = inp.get("dtype", np.float32)
    in_scale, in_zero = inp.get("quantization", (0.0, 0))
    times = []
    all_preds, all_gts = [], []
    for ip in image_paths:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        x = preprocess(img, img_size)
        # preprocess() returns NCHW float32. Convert to model input.
        x = np.expand_dims(x, axis=0)  # (1,3,H,W)
        if expects_nhwc:
            x = np.transpose(x, (0, 2, 3, 1))  # (1,H,W,3)
        if np.dtype(in_dtype) == np.int8:
            if in_scale is None or in_scale == 0:
                raise ValueError("INT8 TFLite input has invalid quantization scale=0")
            x = np.round(x / float(in_scale) + int(in_zero)).astype(np.int8)
            x = np.clip(x, -128, 127)
        elif np.dtype(in_dtype) == np.uint8:
            if in_scale is None or in_scale == 0:
                raise ValueError("UINT8 TFLite input has invalid quantization scale=0")
            x = np.round(x / float(in_scale) + int(in_zero)).astype(np.uint8)
            x = np.clip(x, 0, 255)
        else:
            x = x.astype(np.float32)
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        out = interp.get_tensor(out_idx)[0]
        times.append((time.perf_counter() - t0) * 1000)
        all_preds.append((out[:4], float(out[4])))
        ann_path = Path(ann_dir) / f"{Path(ip).stem}.txt"
        all_gts.append(load_gt_bbox(ann_path))
    return all_preds, all_gts, np.mean(times)


def load_gt_bbox(ann_path):
    if not Path(ann_path).exists():
        return None
    with open(ann_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 5 and float(parts[3]) > 0.01 and float(parts[4]) > 0.01:
                return np.array([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    return None


def compute_metrics(preds, gts, conf_thresh, iou_thresh):
    tp = fp = fn = tn = 0
    ious = []
    for (box, conf), gt in zip(preds, gts):
        if gt is not None:
            if conf >= conf_thresh:
                iou = iou_box(np.array(box), np.array(gt))
                ious.append(iou)
                if iou >= iou_thresh:
                    tp += 1
                else:
                    fp += 1
            else:
                fn += 1
        else:
            if conf >= conf_thresh:
                fp += 1
            else:
                tn += 1
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1 = 2 * prec * rec / (prec + rec + 1e-6)
    avg_iou = np.mean(ious) if ious else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "avg_iou": avg_iou,
            "accuracy": accuracy, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help=".pth, .onnx, or .tflite")
    p.add_argument("--test_images", type=str, required=True)
    p.add_argument("--test_annotations", type=str, required=True)
    p.add_argument("--img_size", type=int, default=224, choices=[160, 224, 416])
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--conf_threshold", type=float, default=0.5)
    p.add_argument("--iou_threshold", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    path = Path(args.model)
    suffix = path.suffix.lower()
    conf_thresh = args.conf_threshold
    iou_thresh = args.iou_threshold
    img_size = args.img_size
    if suffix == ".pth" and HAS_TORCH:
        ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        # Prefer checkpoint metadata over weight-shape inference
        ckpt_img_size = ckpt.get("img_size")
        ckpt_backbone = ckpt.get("backbone")
        if ckpt_img_size is not None:
            if img_size != ckpt_img_size:
                print(f"[info] Using img_size={ckpt_img_size} from checkpoint metadata")
            img_size = ckpt_img_size
        else:
            inferred_backbone, inferred_img_size = _infer_backbone_and_img_size_from_state_dict(state_dict)
            if inferred_img_size is not None and img_size != inferred_img_size:
                print(
                    f"[warn] --img_size {img_size} doesn't match checkpoint ({inferred_backbone}, img_size={inferred_img_size}). "
                    f"Using img_size={inferred_img_size} for evaluation."
                )
                img_size = inferred_img_size
        test_ds = ToothbrushDataset(args.test_images, args.test_annotations, img_size=img_size, is_training=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
        preds, gts, avg_ms = run_pth(state_dict, test_loader, args.device, img_size, conf_thresh, iou_thresh)
        fmt = "PyTorch"
    elif suffix == ".onnx" and HAS_ONNX:
        img_dir = Path(args.test_images)
        image_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        preds, gts, avg_ms = run_onnx(args.model, image_paths, args.test_annotations, img_size, conf_thresh, iou_thresh)
        fmt = "ONNX"
    elif suffix == ".tflite" and (HAS_TFLITE or HAS_LITERT):
        img_dir = Path(args.test_images)
        image_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        preds, gts, avg_ms = run_tflite(args.model, image_paths, args.test_annotations, img_size, conf_thresh, iou_thresh)
        fmt = "TFLite"
    else:
        print("Unsupported format or missing runtime:", suffix)
        return 1
    metrics = compute_metrics(preds, gts, conf_thresh, iou_thresh)
    print(f"Model: {path.name}")
    print(f"Format: {fmt}")
    print("-" * 40)
    print(f"Accuracy:       {metrics['accuracy']:.4f}")
    print(f"Precision:      {metrics['precision']:.4f}")
    print(f"Recall:         {metrics['recall']:.4f}")
    print(f"F1 Score:       {metrics['f1']:.4f}")
    print(f"Avg IoU:        {metrics['avg_iou']:.4f}")
    print(f"True Positives: {metrics['tp']}")
    print(f"False Positives:{metrics['fp']}")
    print(f"False Negatives:{metrics['fn']}")
    print(f"True Negatives: {metrics['tn']}")
    print(f"Inference time: {avg_ms:.2f} ms avg ({1000/avg_ms:.1f} FPS equiv)")
    print("-" * 40)
    return 0


if __name__ == "__main__":
    exit(main())
