# Toothbrush Detection System -- Version 3

v3 is the current active version of the toothbrush tracking pipeline, targeting real-time deployment on Raspberry Pi Zero 2W. It builds on v2 with improved training (focal loss, CIoU, label smoothing, staged fine-tuning), a smaller 160x160 MobileNetV3-Small backbone, and a rewritten tracking layer that replaces ORB feature matching with sparse optical flow.

---

## Why v3?

v2 had two key problems:

1. **Poor precision** (F1=0.613, Precision=0.452) -- too many false positives due to BCE loss not handling class imbalance well.
2. **Tracker drift** -- the ORB feature tracker matched background features (door frames, face edges) instead of the toothbrush, and reported high confidence while drifting away. CNN correction intervals of 60-100 frames were too slow to catch drift.

v3 addresses both:

- **Training improvements** push F1 from 0.613 to 0.790 (+29%) and precision from 0.452 to 0.664 (+47%).
- **Optical flow tracker** tracks actual pixel motion frame-to-frame instead of matching feature descriptors against background. Combined with tighter CNN intervals (5-15 frames) and a drift check, tracking stays locked on the detected object.

---

## v3 Model Performance

| Metric | v2 (224x224) | v3 (160x160) | Change |
|---|---|---|---|
| Accuracy | -- | **87.7%** | new |
| Precision | 0.452 | **0.664** | +47% |
| Recall | 0.953 | **0.975** | +2% |
| F1 | 0.613 | **0.790** | +29% |
| Avg IoU | 0.437 | **0.561** | +28% |
| Inference (ONNX) | ~2.4 ms | **1.6 ms** | -33% |

Trained on grayscale data (`dataset_224_gray`), 87 epochs with early stopping (best at epoch 77, val_loss=2.2619).

### v3 Training Changes (vs v2)
- **Focal loss** (replaces BCE) -- down-weights easy negatives to reduce false positives
- **CIoU loss** (replaces L1) -- better bounding box regression
- **Label smoothing** (0.1) -- regularization
- **Staged fine-tuning** -- backbone frozen for 5 epochs, then unfrozen with differential LR
- **Stronger augmentations** -- MotionBlur, CLAHE, ColorJitter, CoarseDropout, RandomResizedCrop
- **160x160 input** -- smaller than v2's 224x224 for faster inference

### v3 Tracking Changes (vs v2)
- **Optical flow tracker** (default) replaces ORB as the between-CNN tracker
  - Uses Lucas-Kanade sparse optical flow on a grid of points inside the CNN bbox
  - Forward-backward consistency check filters out unreliable point tracks
  - Median displacement is robust to outliers
  - Confidence = ratio of surviving points (meaningful, unlike ORB's inflated match count)
- **Tighter CNN intervals** -- stable=15, normal=10, unstable=5 (was 100/60/20)
- **Drift check** -- if tracker center moves >2x bbox size from last CNN position, snap back and force CNN re-detection
- **Soft re-init from CNN bbox** -- when periodically re-initializing the tracker, use the last CNN position (not the drifted tracker position)
- **State machine with EMA confidence smoothing** -- SEARCHING/TRACKING states with temporal voting
- **Kalman filter** for bbox smoothing and short-term prediction on tracker failure

---

## Folder Structure

```
toothbrush_v3/
├── data/                        # Dataset (symlink or copy from ../data/)
│   └── dataset_224_gray/        # Train/val/test splits (grayscale)
├── models/                      # Exported models for runtime
│   ├── detector_v3_mobilenet_160.onnx        # v3 ONNX (laptop)
│   ├── detector_v3_mobilenet_160_float32.tflite  # v3 TFLite (Pi)
│   ├── detector_mobilenet.onnx               # v2 ONNX (legacy)
│   └── detector_mobilenet_float32.tflite     # v2 TFLite (legacy)
├── checkpoints_v3/              # v3 training checkpoints
│   ├── best_model.pth           # Best v3 checkpoint (epoch 77)
│   └── history.json             # Training history
├── training/
│   ├── dataset.py               # Dataset with v3 augmentations
│   ├── model.py                 # MobileNetV3-Small (160/224) / ResNet18 (416)
│   ├── loss.py                  # Focal + CIoU + label smoothing
│   ├── train.py                 # Training script (staged fine-tuning)
│   ├── evaluate.py              # Eval .pth/.onnx/.tflite
│   ├── classifier_model.py      # Binary brushing classifier model
│   ├── classifier_dataset.py    # Classifier dataset
│   └── train_classifier.py      # Classifier training
├── export/
│   ├── to_onnx.py               # PyTorch -> ONNX
│   ├── to_tflite.py             # ONNX -> TFLite float32
│   ├── quantize_onnx.py         # ONNX -> ONNX INT8
│   └── quantize_tflite.py       # TFLite -> TFLite INT8
├── tracking/
│   ├── detector.py              # CNN inference (ONNX/TFLite)
│   ├── optflow_tracker.py       # Sparse optical flow (Lucas-Kanade) -- DEFAULT
│   ├── orb_tracker.py           # ORB feature tracking (legacy)
│   ├── template_tracker.py      # Template matching tracker
│   ├── optical_flow_tracker.py  # Alternate optical flow (experimental)
│   ├── multi_orb_tracker.py     # Multi-reference ORB
│   ├── frame_diff.py            # Motion mask + ROI hint
│   ├── kalman_tracker.py        # Kalman filter bbox smoothing
│   ├── state_machine.py         # SEARCHING/TRACKING state machine
│   ├── cv_tracker.py            # OpenCV MOSSE/KCF wrapper
│   ├── pipeline.py              # Main tracking pipeline
│   └── mediapipe_hand.py        # Wrist landmark (optional)
├── session/
│   └── brushing_session.py      # Quadrants, timer, motion
├── benchmark/
│   └── benchmark_model.py       # FPS + accuracy benchmarking
├── annotation/
│   └── annotate.py              # Annotation tool
├── preprocessing/               # Frame extraction, augmentation, splitting
├── run.py                       # Main entry point
├── run_classifier.py            # Standalone binary classifier
├── run_experimental_strategies.py  # Compare tracking strategies
├── requirements_laptop.txt
└── requirements_pi.txt
```

---

## Quick Start

### Install

```bash
cd toothbrush_v3

# Laptop
pip install -r requirements_laptop.txt

# Pi
pip install -r requirements_pi.txt
```

### Run the main pipeline

```bash
# Laptop with display -- optical flow tracking (default)
python3 run.py \
  --model models/detector_v3_mobilenet_160.onnx \
  --display \
  --conf_threshold 0.5

# Explicit tracker selection
python3 run.py \
  --model models/detector_v3_mobilenet_160.onnx \
  --display \
  --tracker optflow        # default -- sparse optical flow
  # --tracker orb           # legacy ORB feature matching
  # --tracker mosse         # OpenCV MOSSE correlation filter
  # --tracker kcf           # OpenCV KCF

# Laptop with display -- ONNX runtime forced
python3 run.py \
  --model models/detector_v3_mobilenet_160.onnx \
  --runtime onnx \
  --display

# Pi headless (SSH)
python3 run.py \
  --model models/detector_v3_mobilenet_160_float32.tflite \
  --headless

# Pi with HDMI display
python3 run.py \
  --model models/detector_v3_mobilenet_160_float32.tflite \
  --display
```

**Controls:**
- `SPACE` -- start/stop brushing session
- `r` -- reset tracking pipeline
- `q` -- quit

**Key flags:**

| Flag | Default | Description |
|---|---|---|
| `--model` | (required) | Path to .onnx or .tflite model |
| `--tracker` | optflow | Tracker backend: optflow, orb, mosse, kcf |
| `--img_size` | 160 | Model input size (160 for v3, 224 for v2) |
| `--conf_threshold` | 0.3 | Detection confidence threshold |
| `--detection_interval` | 60 | Base frames between CNN re-runs |
| `--interval_stable` | 15 | CNN interval when tracking is stable |
| `--interval_normal` | 10 | CNN interval when tracking is normal |
| `--interval_unstable` | 5 | CNN interval when tracking is unstable |
| `--no_kalman` | false | Disable Kalman filter smoothing |
| `--no_grayscale` | false | Disable grayscale preprocessing (v3 models need grayscale ON) |
| `--headless` | false | No GUI (Pi SSH mode) |
| `--display` | false | Show GUI window |
| `--camera` | 0 | Camera index |
| `--duration` | 120 | Session duration (seconds) |
| `--save_results` | None | Save session JSON to file |

---

### Evaluate a model

```bash
# Evaluate v3 PyTorch checkpoint
python3 training/evaluate.py \
  --model checkpoints_v3/best_model.pth \
  --test_images data/dataset_224_gray/test/images \
  --test_annotations data/dataset_224_gray/test/labels \
  --conf_threshold 0.5

# Evaluate v3 ONNX
python3 training/evaluate.py \
  --model models/detector_v3_mobilenet_160.onnx \
  --test_images data/dataset_224_gray/test/images \
  --test_annotations data/dataset_224_gray/test/labels \
  --img_size 160 \
  --conf_threshold 0.5

# Evaluate v3 TFLite
python3 training/evaluate.py \
  --model models/detector_v3_mobilenet_160_float32.tflite \
  --test_images data/dataset_224_gray/test/images \
  --test_annotations data/dataset_224_gray/test/labels \
  --img_size 160 \
  --conf_threshold 0.5
```

---

### Train a new model

```bash
python3 training/train.py \
  --train_images data/aug_224_gray/images \
  --train_annotations data/aug_224_gray/labels \
  --val_images data/dataset_224_gray/val/images \
  --val_annotations data/dataset_224_gray/val/labels \
  --backbone mobilenet \
  --img_size 160 \
  --grayscale \
  --batch_size 16 \
  --epochs 100 \
  --lr 1e-3 \
  --use_focal \
  --use_ciou \
  --label_smoothing 0.1 \
  --lambda_conf 3.0 \
  --freeze_epochs 5 \
  --checkpoint_dir checkpoints_v3
```

Key training flags:

| Flag | Default | Description |
|---|---|---|
| `--backbone` | mobilenet | mobilenet or resnet |
| `--img_size` | 160 | 160, 224, or 416 |
| `--grayscale` | false | Train on grayscale images |
| `--use_focal` | true | Focal loss for confidence |
| `--use_ciou` | true | CIoU loss for bounding boxes |
| `--label_smoothing` | 0.1 | Label smoothing factor |
| `--lambda_conf` | 3.0 | Confidence loss weight |
| `--freeze_epochs` | 5 | Epochs to freeze backbone |
| `--backbone_lr` | 1e-4 | Backbone LR after unfreeze |

---

### Export model

```bash
# PyTorch -> ONNX
python3 export/to_onnx.py \
  --checkpoint checkpoints_v3/best_model.pth \
  --output models/detector_v3_mobilenet_160.onnx

# ONNX -> TFLite float32
python3 export/to_tflite.py \
  --onnx models/detector_v3_mobilenet_160.onnx \
  --output models/detector_v3_tflite

cp models/detector_v3_tflite/detector_v3_mobilenet_160_float32.tflite models/
```

---

### Compare tracking strategies

```bash
python3 run_experimental_strategies.py \
  --model models/detector_v3_mobilenet_160.onnx \
  --strategy <baseline|template|optical_flow|batch3|sliding|burst_init> \
  --display
```

---

## Pipeline Architecture

```
Camera Frame
    |
    v
+----------------+     every N frames      +----------------+
|  CNN Detector  |<------------------------|  State Machine  |
|  (160x160      |     (adaptive interval   | SEARCH/TRACK   |
|   MobileNetV3) |      5-15 frames)        +-------+--------+
+-------+--------+                                  |
        | bbox + conf                               |
        v                                           |
+----------------+                                  |
| Optical Flow   |  Lucas-Kanade sparse             |
| Tracker        |  point tracking with             |
| (between CNN)  |  forward-backward check          |
+-------+--------+                                  |
        |                                           |
        v                                           |
+----------------+                                  |
| Drift Check    |  snap back if tracker            |
|                |  > 2x bbox from CNN              |
+-------+--------+                                  |
        |                                           |
        v                                           |
+----------------+                                  |
| Kalman Filter  |  bbox smoothing +                |
|                |  prediction on failure            |
+-------+--------+                                  |
        |                                           |
        v                                           |
+----------------+                                  |
| Frame Diff     |  fallback ROI recovery  ---------+
+-------+--------+
        |
        v
+----------------+
|  Brushing      |  face/mouth detection,
|  Session       |  quadrants, timer, motion
+----------------+
```

**How it works between CNN detections:**

1. CNN detects the toothbrush and returns a bbox
2. A grid of points is sampled inside the bbox
3. Each subsequent frame, Lucas-Kanade optical flow tracks those points
4. Median displacement of surviving points shifts the bbox
5. Forward-backward check rejects unreliable point tracks
6. If too many points are lost or tracker drifts too far from CNN, CNN is forced to re-run
7. Periodically (every ~10 tracker frames), points are re-seeded from the last CNN bbox

---

## Design Choices

- **Grayscale training**: All models trained on 3-channel grayscale (gray converted to RGB shape). Matches Pi camera conditions and simplifies preprocessing.
- **160x160 input**: Smaller than v2's 224x224 -- faster inference with comparable accuracy due to improved loss functions.
- **Focal loss + CIoU**: Main driver of precision improvement (45% to 66%).
- **Staged fine-tuning**: Backbone frozen for 5 epochs prevents catastrophic forgetting of pretrained features.
- **Optical flow over ORB**: ORB matched background features and drifted with high confidence. Optical flow tracks actual pixel motion and gives meaningful confidence through point survival ratio.
- **Tight CNN intervals (5-15 frames)**: CNN inference is fast enough (1.6ms ONNX) that running it frequently is cheap insurance against tracker drift.

---

## Requirements

- **Laptop:** `requirements_laptop.txt` -- torch, torchvision, onnxruntime, opencv, albumentations
- **Pi:** `requirements_pi.txt` -- tflite-runtime (or ai-edge-litert), opencv-headless

For detailed per-file specs, see **[DOCUMENTATION.md](DOCUMENTATION.md)**.

---

## Integration with Hand-Gesture Pipeline

The v3 `TrackingPipeline` is imported by [`hand-gesture-recognition-using-onnx/app.py`](../hand-gesture-recognition-using-onnx/README_en.md) to provide CNN toothbrush detection as a **gate** for the hand landmark-based brushing tracker.

**How it connects:**
- `app.py` imports `TrackingPipeline` from `toothbrush_v3/tracking/pipeline.py`
- CNN runs in SCANNING mode until a toothbrush bbox overlaps a detected hand
- Once confirmed, hand landmarks take over for orientation/zone/motion tracking
- CNN periodically re-verifies brush presence (every ~90 frames)
- If brush is lost, drops back to SCANNING

This integration runs on **laptop only** — the combined pipeline (palm detection + hand landmarks + v3 CNN) is too heavy for RPi Zero 2W. For Pi deployment, use [`v3_pi/`](../v3_pi/).
