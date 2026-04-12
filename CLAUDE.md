# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Toothbrush detection and brushing-quality monitoring system targeting Raspberry Pi Zero 2W deployment. Uses a hybrid CNN + classical CV tracking approach to maintain real-time performance on resource-constrained hardware.

Multiple experiment versions coexist: `Version1/` (baseline), `toothbrush_v2/` (pipeline cleanup), `toothbrush_v3/` (current active development), `v3_pi/` (Pi deployment variant), `hand-gesture-recognition-using-onnx/` (hand landmark approach).

## Architecture

### Core Detection Pipeline (v3)

The system uses a **single-object detector** (not a classifier) that outputs 5 values: `[x_center, y_center, width, height, confidence]`, all sigmoid-activated and normalized to [0,1].

**Model**: `toothbrush_v3/training/model.py` — `ToothbrushDetector` with swappable backbone:
- `resnet` (ResNet18, 416x416 input)
- `mobilenet` (MobileNetV3-Small, 224 or 160 input — preferred for Pi)

**Loss**: `toothbrush_v3/training/loss.py` — Focal loss for confidence + CIoU for bbox regression. Key hyperparams: `lambda_box=5.0`, `lambda_conf=3.0`, `label_smoothing=0.1`.

**Training** uses staged fine-tuning: backbone frozen for first N epochs (head-only), then unfrozen with differential LR (head_lr vs backbone_lr).

### Tracking Pipeline (v3)

`toothbrush_v3/tracking/pipeline.py` — `TrackingPipeline` orchestrates:
1. **CNN detector** (`tracking/detector.py`) — runs periodically or when tracking is lost
2. **Tracker backend** (selectable: `orb`, `optflow`, `mosse`, `kcf`, or `none` for CNN-only)
3. **State machine** (`tracking/state_machine.py`) — SEARCHING/TRACKING with temporal voting, EMA confidence smoothing
4. **Kalman filter** (`tracking/kalman_tracker.py`) — bbox smoothing and prediction during gaps
5. **Frame differencing** (`tracking/frame_diff.py`) — ROI hints when both CNN and tracker fail
6. **Adaptive detection interval** — stable tracking = less frequent CNN, unstable = more frequent

The hybrid approach runs CNN every N frames (~60 default) and uses cheap tracking in between, achieving 12-15 FPS on Pi vs <2 FPS with CNN every frame.

### v3_pi Deployment

`v3_pi/` is a stripped-down variant for Pi: CNN-only mode (no classical tracker), MobileNetV3-Small 160x160 TFLite, Kalman smoothing. Includes a `FramebufferDisplay` class for direct `/dev/fb0` output without X11.

### Brushing Session

`session/brushing_session.py` (in v3, v3_pi, hand-gesture) — tracks brushing duration, mouth quadrant coverage (UL/UR/LL/LR, 30s each target), and motion detection.

## Commands

### Training (v3, run from `toothbrush_v3/`)

```bash
# Train with MobileNet backbone (default for Pi deployment)
python training/train.py \
    --train_images data/dataset_224_gray/train/images \
    --train_annotations data/dataset_224_gray/train/labels \
    --val_images data/dataset_224_gray/val/images \
    --val_annotations data/dataset_224_gray/val/labels \
    --backbone mobilenet --img_size 224 --grayscale \
    --epochs 100 --batch_size 16 --device cuda

# Evaluate on test set (supports .pth, .onnx, .tflite)
python training/evaluate.py \
    --test_images data/dataset_224_gray/test/images \
    --test_annotations data/dataset_224_gray/test/labels \
    --checkpoint checkpoints/best_model.pth
```

### Export (v3)

```bash
# PyTorch -> ONNX
python export/to_onnx.py --checkpoint checkpoints/best_model.pth --output export/model.onnx

# ONNX -> TFLite (uses onnx2tf externally)
python export/to_tflite.py ...

# Quantization
python export/quantize_onnx.py ...
python export/quantize_tflite.py ...
```

### Inference (v3)

```bash
# Laptop with display
python run.py --model checkpoints/best_model.pth --display --img_size 224

# Pi headless (SSH)
python run.py --model export/model.tflite --headless --img_size 160

# CNN-only mode with Kalman (default and recommended for v3)
python run.py --model export/model.onnx --tracker none --conf_threshold 0.3

# With classical tracker
python run.py --model export/model.onnx --tracker orb
```

### Data Pipeline (v3, from `toothbrush_v3/`)

```bash
python preprocessing/extract_frames.py ...     # Video -> frames
python preprocessing/augment.py ...             # Data augmentation
python preprocessing/split.py ...               # Train/val/test split
python preprocessing/validate.py ...            # Check annotation quality
python preprocessing/deduplicate.py ...         # Remove duplicate images
```

### Hand Gesture Approach

```bash
cd hand-gesture-recognition-using-onnx
source .venv/bin/activate
python app.py  # ONNX hand landmark + gesture pipeline
```

## Dependencies

- **Laptop/dev**: `toothbrush_v3/requirements_laptop.txt` — torch, onnxruntime, mediapipe, opencv-python, albumentations
- **Pi**: `toothbrush_v3/requirements_pi.txt` — tflite-runtime, opencv-python-headless, mediapipe
- Python 3.10

## Key Constraints

- **Target device**: Raspberry Pi Zero 2W (512MB RAM, quad-core ARM Cortex-A53). Every architectural decision should consider memory and compute budget.
- **Grayscale preprocessing**: v3 models default to grayscale input (`--grayscale` flag in training, `grayscale=True` in pipeline). Must match between training and inference.
- **Annotation format**: YOLO format — `class x_center y_center width height` (normalized). Negative samples use point annotations `0 0.5 0.5 0.0 0.0`.
- **Model weights and data are gitignored** (`.pth`, `.onnx`, `.tflite`, `data/`, `checkpoints/`).
- Each version folder (`Version1/`, `toothbrush_v2/`, `toothbrush_v3/`, `v3_pi/`) is semi-independent with its own imports using `sys.path.insert`. Run scripts from within the version directory.
