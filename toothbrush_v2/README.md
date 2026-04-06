# Toothbrush Detection System — Version 2

**Self-contained v2 implementation** living in a single subfolder. No changes to the parent repo’s current files.

- **Single entry point:** `run.py` (laptop + Pi, display/headless/benchmark) for the detection + quadrant system.
- **Detector backbones:** ResNet18 (416×416) and **MobileNetV3-Small** (224×224); v2 runtime uses the MobileNet 224×224 detector.
- **Three-layer tracking at runtime:** CNN detector → ORB feature tracker → frame-difference ROI recovery. (MediaPipe wrist ROI helper exists but is not wired into the live pipeline by default.)
- **Session / brushing quality:** `BrushingSession` does face + mouth detection, quadrants (UL/UR/LL/LR), motion gating, and overlays.
- **Unified evaluation:** `training/evaluate.py` and `benchmark/benchmark_model.py` run on `.pth`, `.onnx`, `.tflite` (float32/INT8) and report Precision, Recall, F1, IoU, and inference time.
- **Export + quantization:** ONNX and TFLite float32, plus INT8 variants; benchmark script to pick the best model for Pi.

For **exhaustive** per-file specs, flags, and “what to change to get what,” see **[DOCUMENTATION.md](DOCUMENTATION.md)**.

---

## Folder structure

```
toothbrush_v2/
├── data/                    # Symlink or copy from ../data/
├── annotation/
│   └── annotate.py          # Annotation tool (cleaned up)
├── preprocessing/
│   ├── extract_frames.py    # Video → frames
│   ├── deduplicate.py       # MD5 dedup
│   ├── augment.py           # Augmentation (--color / --grayscale, --img_size 416|224)
│   ├── split.py             # Train/val/test split
│   └── validate.py          # Annotation validation
├── training/
│   ├── dataset.py           # PyTorch dataset (RGB + grayscale)
│   ├── model.py             # ResNet18 or MobileNetV3-Small
│   ├── loss.py              # DetectionLoss
│   ├── train.py             # Training script
│   └── evaluate.py          # Eval on .pth / .onnx / .tflite (incl. INT8)
├── export/
│   ├── to_onnx.py           # PyTorch → ONNX
│   ├── to_tflite.py         # ONNX → TFLite float32
│   ├── quantize_onnx.py     # ONNX → ONNX INT8
│   └── quantize_tflite.py   # TFLite → TFLite INT8
├── benchmark/
│   └── benchmark_model.py   # FPS + accuracy for all variants (laptop + Pi)
├── tracking/
│   ├── detector.py          # CNN only (ONNX/TFLite)
│   ├── orb_tracker.py       # ORB feature tracking
│   ├── template_tracker.py  # v1-style template matching tracker (CNN-initialized)
│   ├── frame_diff.py        # Motion mask + ROI hint
│   ├── mediapipe_hand.py    # Wrist landmark for re-init
│   └── pipeline.py          # Three-layer process_frame() (CNN → ORB → frame_diff)
├── session/
│   └── brushing_session.py  # Quadrants, timer, motion (cleaned from parent)
├── run.py                   # Single entry point
├── requirements_laptop.txt
├── requirements_pi.txt
├── README.md
└── DOCUMENTATION.md
```

---

## Quick start — detector + quadrant app

```bash
cd toothbrush_v2

# Laptop: install dev deps
pip install -r requirements_laptop.txt

# Data: symlink or copy parent data if not already present
ln -s ../data data   # or cp -r ../data data

# (1) Run with display (laptop or Pi + HDMI) using the 224×224 MobileNet detector
python3 run.py \
  --model models/detector_mobilenet_float32.tflite \
  --display \
  --detection_interval 30 \
  --conf_threshold 0.80

# (2) Pi, headless (SSH)
python3 run.py \
  --model models/detector_mobilenet_int8.tflite \
  --headless

# (3) Pi, with HDMI
python3 run.py \
  --model models/detector_mobilenet_int8.tflite \
  --display

# (4) Force ONNX runtime (laptop only)
python3 run.py \
  --runtime onnx \
  --model models/detector_mobilenet.onnx

# (5) Benchmark only (FPS + accuracy, no session)
python3 benchmark/benchmark_model.py \
  --test_images data/dataset_224_gray/test/images \
  --test_annotations data/dataset_224_gray/test/labels \
  --models models
```

No separate `run_pi_ml.py`, `run_pi_headless.py`, or `run_brushing_session.py` — only **`run.py`** with flags.

---

## Binary brushing classifier from labeled videos (standalone)

In addition to the detection model (with bounding boxes), v2 supports training a **binary classifier** from labeled videos (`positive*.mp4` = brushing, `negative*.mp4` = no brushing). This classifier is currently **standalone** (not yet wired into `run.py`); you can train and evaluate it on the laptop and later export it for Pi.

Workflow:

```bash
cd toothbrush_v2

# 1) Extract frames from positive*/negative* videos
python3 preprocessing/extract_frames_labeled.py \
  --videos_dir data \
  --output_dir data/frames \
  --fps 3

# 2) Split frames by VIDEO (all frames from one video -> same split)
python3 preprocessing/split_by_video.py \
  --frames_dir data/frames \
  --output_dir data \
  --train_ratio 0.8
# Creates: data/frames_train/{positive,negative}, data/frames_val/{positive,negative}

# 3) Train grayscale MobileNet classifier (laptop)
python3 training/train_classifier.py \
  --train_root data/frames_train \
  --val_root data/frames_val \
  --backbone mobilenet \
  --batch_size 32 \
  --epochs 30 \
  --grayscale
# Checkpoints: checkpoints_classifier/best_classifier.pth

# 4) Quick sanity-check on a few val frames
python3 - << 'PY'
import sys, torch, cv2
from pathlib import Path
from glob import glob
sys.path.insert(0, str(Path(__file__).resolve().parent))
from training.classifier_model import ToothbrushPresenceClassifier
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2

ckpt = torch.load("checkpoints_classifier/best_classifier.pth", map_location="cpu")
backbone = ckpt.get("backbone", "mobilenet")
img_size = ckpt.get("img_size", 224)
model = ToothbrushPresenceClassifier(backbone=backbone, pretrained=False, img_size=img_size)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
transform = Compose([Resize(img_size, img_size),
                     Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
                     ToTensorV2()])

def pick_one(pattern):
    files = glob(pattern)
    return files[0] if files else None

paths = [
    pick_one("data/frames_val/positive/*.jpg"),
    pick_one("data/frames_val/negative/*.jpg"),
]

with torch.no_grad():
    for p in paths:
        if p is None: continue
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = transform(image=img)["image"].unsqueeze(0)
        prob = torch.sigmoid(model(x).squeeze(1)).item()
        print(f"{p}: brushing_prob={prob:.3f}")
PY
```

Later, you can export this classifier to ONNX / TFLite and integrate it into the runtime pipeline similarly to the detector.

---

## Experimental tracking strategies (research / Pi tuning)

For comparing different ways of balancing CNN vs classical tracking, use:

```bash
python3 run_experimental_strategies.py \
  --model models/detector_mobilenet_float32.tflite \
  --strategy <baseline|template|batch3|sliding|optical_flow|burst_init> \
  --detection_interval 30 \
  --conf_threshold 0.80 \
  --display
```

- **baseline**: current v2 logic — CNN + ORB + frame_diff.
- **template**: v1-style **CNN + template matching** (CNN initializes a template from the bbox; template matching tracks between CNN runs).
- **batch3**: CNN “burst” of 3 frames every `detection_interval`, then ORB, with median-of-3 anchoring.
- **sliding**: CNN every N frames (`detect_every` in code) with a cache of recent detections; ORB in between.
- **optical_flow**: CNN + Lucas–Kanade optical flow tracker (no ORB, no frame_diff).
- **burst_init**: CNN bursts + **multi-reference ORB** (`MultiReferenceORBTracker`) initialized from several consecutive detections for more stable tracking.

Template tuning knobs (for `--strategy template`):

- `--template_threshold` (default `0.6`): higher = fewer false matches, but more tracking drops.
- `--template_margin` (default `0.5`): search window size around last bbox (relative to bbox size). Higher = more robust to fast motion, but slower and more false matches.

The window overlay always shows: method (`cnn`, `orb`, `flow`, etc.), confidence, and counters for CNN / ORB / FLOW / frame_diff / failures so you can compare strategies on real runs (including on the Pi).

---

## Recommended workflow — detector (v2)

| Step | Action | Script |
|------|--------|--------|
| 1 | Collect video | — |
| 2 | Extract frames | `preprocessing/extract_frames.py` |
| 3 | Annotate | `annotation/annotate.py` |
| 4 | Deduplicate | `preprocessing/deduplicate.py` |
| 5 | Validate | `preprocessing/validate.py` |
| 6 | Augment RGB 224×224 | `preprocessing/augment.py --img_size 224 --color` |
| 7 | Augment grayscale 224×224 | `preprocessing/augment.py --img_size 224 --grayscale` |
| 8 | Split | `preprocessing/split.py` |
| 9 | Train MobileNet | `training/train.py --backbone mobilenet --img_size 224 --train_images data/dataset_224_gray/train/images --train_annotations data/dataset_224_gray/train/labels --val_images data/dataset_224_gray/val/images --val_annotations data/dataset_224_gray/val/labels` |
| 10 | Eval PyTorch | `training/evaluate.py --model checkpoints/best_model.pth --test_images data/dataset_224_gray/val/images --test_annotations data/dataset_224_gray/val/labels --img_size 224` |
| 11 | Export | `export/to_onnx.py` → `to_tflite.py` → `quantize_onnx.py` → `quantize_tflite.py` |
| 12 | Benchmark | `benchmark/benchmark_model.py` (laptop + Pi) |
| 13 | Pick best model | From F1 vs FPS tradeoff (F1 / Recall vs FPS) |
| 14 | Run full system | `run.py --model <best>.tflite --headless` (or `--display`) |

Details and CLI flags for each script are in **DOCUMENTATION.md**.

---

## Requirements

- **Laptop:** `requirements_laptop.txt` — torch, onnxruntime, mediapipe, opencv, albumentations.
- **Pi:** `requirements_pi.txt` — tflite-runtime, opencv-headless, mediapipe (Pi build).

---

## Relation to parent repo

- **Parent:** `README.md`, `process.md`, `DOCUMENTATION.md` (root) describe the **current (v1)** pipeline and deployment.
- **This folder:** `toothbrush_v2/` is **v2** — new structure, MobileNet, four-layer tracking, single `run.py`, and unified eval/export/benchmark. Parent files are **not** modified.

Session and quadrant logic in `session/brushing_session.py` is a cleaned version of parent `core/brushing_session.py`; tracking pipeline supports both ONNX and TFLite as in parent `tracking/onnx_tracker.py` (and TFLite equivalent).

---

## Design choices (for implementers)

- **MobileNet training:** Start with **RGB only** (safer, better pretrain benefit). Add **grayscale** as a later experiment; augment supports both via `--color` / `--grayscale`.
- **Tracking:** MediaPipe and frame-diff run only on **tracking failure** (recovery), not every frame, so they add no cost when tracking is good.

For full per-file behavior, arguments, and “what to change where,” see **[DOCUMENTATION.md](DOCUMENTATION.md)**.
