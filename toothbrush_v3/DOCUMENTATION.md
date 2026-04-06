# Toothbrush v2 — Exhaustive Documentation

This document specifies **every file** in `toothbrush_v2/`: purpose, arguments, behavior, and **what to change** to get a given outcome. Use it as the single source of truth for implementation and extension.

---

## Table of Contents

1. [Reference: Parent Repo (What to Preserve)](#1-reference-parent-repo-what-to-preserve)
2. [Data and Annotation](#2-data-and-annotation)
3. [Preprocessing](#3-preprocessing)
4. [Training](#4-training)
5. [Export](#5-export)
6. [Benchmark](#6-benchmark)
7. [Tracking](#7-tracking)
8. [Session](#8-session)
9. [Single Entry Point: run.py](#9-single-entry-point-runpy)
10. [Extensibility and Conventions](#10-extensibility-and-conventions)

---

## 1. Reference: Parent Repo (What to Preserve)

**Do not modify** parent repo files. v2 lives entirely in `toothbrush_v2/`. These references are for **logic to reimplement or adapt** inside v2.

### 1.1 Session / quadrant logic — `../core/brushing_session.py`

The current session manager does the following; `session/brushing_session.py` in v2 should be a **cleaned** version of this behavior:

- **Config:** `min_session_duration=120`, `quadrant_target_duration=30`, `motion_history_size=90`, `min_brushing_freq=1.5`, `max_brushing_freq=5.0`.
- **State:** `session_active`, `session_start_time`, `quadrant_times` (UL, UR, LL, LR), `current_quadrant`, `brush_positions` (deque), motion history per quadrant.
- **Face/mouth:** Uses `cv2.CascadeClassifier` (haar face) → face box → mouth = bottom 40% of face. `_is_near_mouth(brush_bbox, mouth_box)` uses brush center and expanded mouth region (e.g. margin `max(mw,mh)//2`).
- **Quadrant:** `_get_quadrant(brush_bbox, mouth_box)` from brush center vs mouth center: upper/lower, left/right → UL, UR, LL, LR.
- **Motion:** `_is_brush_moving(motion_threshold=5.0)` over last 5 positions; timer **only increments when moving**.
- **Update:** `update(frame, brush_bbox)` → detect face → mouth region → if brush near mouth and moving → add to quadrant time, update `last_update_time`.
- **Output:** `_get_status()` (elapsed, total_progress, quadrant_times, quadrant_progress, is_complete), `get_session_summary()` (duration_met, coverage_met, overall_success), `visualize_status(frame, status)`.

**What to change in v2 session:**

- To change target duration: same params in constructor (or make them CLI/env).
- To relax “near mouth”: increase margin in `_is_near_mouth` (e.g. `margin = max(mw, mh)` instead of `//2`).
- To make face detection more tolerant: lower `minSize` in `detectMultiScale` (e.g. `(30,30)` instead of `(100,100)`).

### 1.2 ONNX tracker path — `../tracking/onnx_tracker.py`

The current ONNX tracker defines the **contract** that v2’s pipeline must support for the ONNX path:

- **Init:** `model_path`, `confidence_threshold=0.85`, `detection_interval=60`, `img_size=416`. Loads ONNX with `onnxruntime`, CPU only. State: `template`, `last_bbox`, `is_tracking`, `frames_since_detection`; stats: `onnx_detections`, `template_matches`, `failures`.
- **Preprocess:** Resize to `(img_size, img_size)`, BGR→RGB, normalize with ImageNet mean/std, NCHW, float32.
- **Output:** Model outputs 5 values: `x_center, y_center, width, height, confidence` (normalized). Convert to pixel bbox and clip to frame.
- **Arbiter:** `need_detection = not self.is_tracking or frames_since_detection >= detection_interval`. If need_detection → run ONNX; on success init template and return bbox, conf, `'onnx'`. Else template match; on success return bbox, conf, `'template'`; on failure set `is_tracking=False`, `frames_since_detection = detection_interval`, return None.

v2’s `tracking/detector.py` should run **CNN-only** (ONNX or TFLite); `tracking/pipeline.py` should use this detector in the first layer and keep ONNX behavior consistent with the above (same input shape, normalization, output interpretation).

---

## 2. Data and Annotation

### 2.1 `data/`

- **Role:** All datasets (raw videos, frames, annotations, consolidated, augmented, train/val/test). Use **symlink or copy** from parent: `ln -s ../data data` or `cp -r ../data .`.
- **Expected layout (same as parent):** `raw_videos/`, `extracted_frames/`, `annotations/` (or per-source labels), `consolidated/` (or equivalent after dedup), `augmented/`, `dataset/` with `train/images`, `train/labels`, `val/`, `test/`.
- **What to change:** To use a different root, change paths in preprocessing/training scripts (or set a single `DATA_ROOT` and use it everywhere).

### 2.2 `annotation/annotate.py`

- **Role:** GUI to draw bounding boxes for toothbrush; save in YOLO format. Cleaned-up version of parent `run_annotation.py`.
- **Expected CLI (example):**
  - `--images DIR` — folder of images.
  - `--output DIR` — where to write label files (one `.txt` per image).
- **Output format:** YOLO: `class_id x_center y_center width height` (normalized [0,1]). Class 0 = toothbrush. **Negative samples:** `0 x y 0.0 0.0` (point annotation, no box).
- **What to change:** To add classes, extend class_id and legend; keep 0 = toothbrush and width/height 0 for “no brush” so training/eval stay compatible.

---

## 3. Preprocessing

All scripts read/write under `data/` (or configured root). Paths below are relative to that.

### 3.1 `preprocessing/extract_frames.py`

- **Role:** Extract frames from videos for annotation.
- **Suggested CLI:**
  - `--video PATH` (or `--videos DIR` for batch).
  - `--output DIR` (e.g. `data/extracted_frames/`).
  - `--fps FLOAT` — frames per second (default e.g. 5).
- **Behavior:** Decode video, sample at `--fps`, save as `frame_0001.jpg`, `frame_0002.jpg`, etc. Support common formats (mp4, avi, mov).
- **What to change:** To change naming or format, edit the write loop; to change codec/quality, add OpenCV `VideoWriter` or image encode options.

### 3.2 `preprocessing/deduplicate.py`

- **Role:** MD5-based deduplication of images; keep one copy and its annotation.
- **Suggested CLI:**
  - `--images DIR` (or multiple dirs).
  - `--annotations DIR` (matching structure or list).
  - `--output DIR` (e.g. `data/consolidated/` with `images/` and `labels/`).
- **Behavior:** Compute MD5 per image; keep first of each hash; copy image + corresponding annotation to `output`. Print counts (total, duplicates removed).
- **What to change:** To use a different hash (e.g. perceptual), replace the hash step; keep same CLI so the rest of the pipeline is unchanged.

### 3.3 `preprocessing/augment.py`

- **Role:** Data augmentation with **two modes** and **two sizes**.
- **Modes (flag):**
  - `--color`: RGB augmentation (current-style: flip, brightness/contrast, rotate, blur, noise, compression).
  - `--grayscale`: Same transforms but convert to grayscale first; **save as 3-channel gray** so downstream input stays `(3, H, W)` and no change in model/dataset code.
- **Size (flag):**
  - `--img_size 416` — for ResNet18 (current).
  - `--img_size 224` — for MobileNet retraining.
- **Suggested CLI:** `--images`, `--annotations`, `--output`, `--count N` (augmented copies per image), `--img_size {416|224}`, `--color` or `--grayscale`.
- **Transforms to include (same as current + two more):** Horizontal flip, brightness/contrast, rotation (e.g. ±15°), blur, noise, compression; **plus grayscale (when --grayscale)** and **resize** to `(img_size, img_size)`. Use albumentations with bbox_params (YOLO format, min_visibility/min_area) for positives; for negatives (point annotations), apply same pipeline without bbox.
- **What to change:** To add a new transform, add it to the Compose; to support another input size, add another `--img_size` and use it in resize. Run **twice** for two sizes: e.g. `--img_size 416 --color` and `--img_size 224 --color` (and optionally `--img_size 224 --grayscale`).

### 3.4 `preprocessing/split.py`

- **Role:** Train/val/test split preserving **augmentation groups** (all augments of one base image in the same split).
- **Suggested CLI:** `--images`, `--annotations`, `--output`, `--train_ratio`, `--val_ratio`, `--test_ratio` (e.g. 0.7, 0.15, 0.15).
- **Behavior:** Group by base name (strip augmentation suffix); split groups; write `output/train/images`, `output/train/labels`, same for `val` and `test`. Maintain positive/negative ratio if possible (stratify by “has bbox” vs “point only”).
- **What to change:** To change ratios, use CLI; to change grouping key, change the key derivation from filename.

### 3.5 `preprocessing/validate.py`

- **Role:** Check annotation quality before training.
- **Suggested CLI:** `--images DIR`, `--annotations DIR`.
- **Checks:** (1) Every image has a label file. (2) Bbox in [0,1]. (3) Point annotations (w,h < small epsilon) treated as negatives. (4) No corrupted/malformed lines. (5) Valid class id. Print stats: total, with annotations, valid bboxes, point annotations, errors.
- **What to change:** To add checks (e.g. aspect ratio, min size), add a new check and optional `--fix` to auto-correct where safe.

---

## 4. Training

### 4.1 `training/dataset.py`

- **Role:** PyTorch Dataset that loads images and YOLO labels; supports **RGB and grayscale** without changing input channels.
- **Output:** Each item = (image_tensor, target). Image: `(3, H, W)` — either RGB or 3-channel gray (so model always sees 3 channels). Target: dict or tensor with at least `boxes` (normalized x_center, y_center, w, h) and `has_object` (or class); for negatives, `has_object=0`, boxes ignored in loss.
- **What to change:** To add another input size, add a resize/crop in the loader; to add classes, extend target dict. Keep `(3, H, W)` so `model.py` does not branch on input channels.

### 4.2 `training/model.py`

- **Role:** Two backbones selectable by flag; same head and output.
- **Backbones:**
  - **ResNet18:** Input `(3, 416, 416)`, ~11.7M params, same as current.
  - **MobileNetV3-Small:** Input `(3, 224, 224)`, ~2.5M params; ~3× faster inference, ~4× smaller.
- **Output:** 5 values: `[x_center, y_center, width, height, confidence]` (normalized). Same head for both; only backbone and input size swap.
- **Suggested CLI/API:** `--backbone resnet` or `--backbone mobilenet`. Training script passes this so the same `train.py` and loss work for both.
- **What to change:** To add another backbone, add a branch in model factory and an input size; keep output shape (5,) and normalization (0–1) so export and tracking stay unchanged.

### 4.3 `training/loss.py`

- **Role:** `DetectionLoss`: bbox L1 + confidence BCE; same as current. For positives: box loss + confidence target 1; for negatives: confidence target 0 only. Weights: e.g. λ_box=5.0, λ_conf=1.0.
- **What to change:** To reweight, change λ; to switch to IoU loss for box, replace the box term only; keep interface (predictions [N,5], targets with has_object and boxes).

### 4.4 `training/train.py`

- **Role:** Full training loop; backbone and image size from flags.
- **Suggested CLI:** `--train_images`, `--train_annotations`, `--val_images`, `--val_annotations`, `--backbone {resnet|mobilenet}`, `--img_size {416|224}`, `--epochs`, `--batch_size`, `--lr`, `--device`, `--checkpoint_dir` (e.g. `checkpoints/`). Use `dataset.py` and `model.py` with same `img_size`/backbone.
- **Behavior:** Train with DetectionLoss, validation each epoch, save best by val loss, optional early stopping (e.g. patience 10). Log to TensorBoard if desired.
- **What to change:** To change optimizer/scheduler, edit the training block; to add mixed precision, wrap model and loss; keep checkpoint format (state_dict) so export scripts can load it.

### 4.5 `training/evaluate.py`

- **Role:** Evaluate **any** model format on the **same test set**, with one script.
- **Supported formats:** PyTorch `.pth`, ONNX `.onnx`, TFLite `.tflite` (float32 or INT8). Auto-detect from extension or `--format`.
- **Suggested CLI:** `--model PATH`, `--test_images`, `--test_annotations`, `--conf_threshold`, `--iou_threshold`, optional `--batch_size` for PyTorch.
- **Metrics:** Precision, Recall, F1, Avg IoU; counts (TP, FP, FN); **inference time** (e.g. mean ms and FPS equiv) per format.
- **Output (example):**
  ```
  Model: brush_detector_mobilenet_int8.tflite
  Format: TFLite INT8
  ──────────────────────────────────────────
  Precision:      0.71
  Recall:         0.88
  F1 Score:       0.79
  Avg IoU:        0.61
  True Positives: 207
  False Positives: 84
  False Negatives: 28
  Inference time: 38ms avg (26 FPS equiv)
  ──────────────────────────────────────────
  ```
- **What to change:** To add a new format (e.g. another runtime), add a loader and a run_inference(path, batch) stub; keep the same metric aggregation so all formats remain comparable.

---

## 5. Export

### 5.1 `export/to_onnx.py`

- **Role:** PyTorch → ONNX; same as current pipeline.
- **Suggested CLI:** `--checkpoint PATH`, `--output PATH`, optional `--img_size` (416 or 224 to match backbone). Export with fixed batch=1, opset 11+, constant folding.
- **What to change:** For dynamic batch, set dynamic_axes; for a new backbone, ensure the checkpoint and img_size match.

### 5.2 `export/to_tflite.py`

- **Role:** ONNX → TFLite float32 via onnx2tf (or equivalent). Same as current.
- **Suggested CLI:** `--onnx PATH`, `--output DIR` or `--output_file PATH`. Produce float32 TFLite (and optionally float16 in same dir).
- **What to change:** To change converter options (e.g. optimizations), adjust the converter flags; keep output name predictable so benchmark and run.py can find it.

### 5.3 `export/quantize_onnx.py`

- **Role:** ONNX float → ONNX INT8 (static quantization) using a **representative dataset** (e.g. sample from train/val).
- **Suggested CLI:** `--model PATH`, `--output PATH`, `--calibration_images DIR` (or list), `--num_calibration N`. Run model on N images, collect activation stats, build INT8 ONNX.
- **What to change:** To use different calibration data or more samples, change CLI; to try per-channel vs per-tensor, adjust quantization config.

### 5.4 `export/quantize_tflite.py`

- **Role:** TFLite float32 → TFLite INT8 with representative dataset.
- **Suggested CLI:** `--model PATH`, `--output PATH`, `--calibration_images DIR`, `--num_calibration N`. Use TFLiteConverter with INT8 and representative_dataset.
- **What to change:** Same idea as quantize_onnx: calibration set and size; keep output naming consistent.

---

## 6. Benchmark

### 6.1 `benchmark/benchmark_model.py`

- **Role:** Run **all** model variants (e.g. ResNet/MobileNet, float32/INT8, ONNX/TFLite) and report **FPS + accuracy** on the same test set. Works on **laptop and Pi** (same script, different machine = different FPS).
- **Suggested CLI:** `--test_images`, `--test_annotations`, `--models DIR` (folder of .onnx/.tflite) or list of paths. Optional `--warmup`, `--repeat`.
- **Output:** Table or list: model name, format, Precision, Recall, F1, IoU, mean inference ms, FPS. So you can pick the best F1 vs FPS tradeoff for Pi.
- **What to change:** To add a new format, reuse the same inference/eval logic as in `evaluate.py` and add a row; to benchmark only a subset, filter by path or naming pattern.

---

## 7. Tracking

### 7.1 `tracking/detector.py`

- **Role:** **CNN-only** detection: load ONNX or TFLite, run on a frame (or crop), return bbox + confidence. No template, no state. Used by pipeline as Layer 1.
- **API (example):** `detect(frame, roi=None)` → (bbox, confidence) or (None, 0.0). If `roi` (x,y,w,h) given, crop and run on crop then map back to frame coordinates.
- **Preprocess:** Same as parent: resize to model input size, BGR→RGB, ImageNet normalize, NCHW. Support both 416 and 224 depending on model.
- **What to change:** To add another runtime, add a branch and same preprocess/postprocess; keep (bbox, confidence) interface for pipeline.

### 7.2 `tracking/orb_tracker.py`

- **Role:** ORB feature tracking in a search region around last bbox. Used when CNN is not run this frame (Layer 2).
- **API (example):** `init(frame, bbox)` to set keypoints/descriptors from bbox patch; `update(frame)` → (bbox, confidence) or (None, 0.0). Search region e.g. 1.5× bbox; match with ORB; if enough good matches, return new bbox.
- **What to change:** To tune sensitivity, change match threshold or min number of inliers; to try another descriptor (e.g. AKAZE), swap the extractor/matcher.

### 7.3 `tracking/template_tracker.py`

- **Role:** v1-style **template matching** tracker: CNN (from `tracking/detector.py`) provides an initial bbox; this module extracts a template patch and uses `cv2.matchTemplate` to track between CNN calls.
- **API:** `init(frame, bbox) -> bool`, `update(frame) -> (bbox, score)` where score is the `TM_CCOEFF_NORMED` max value.
- **Key parameters:**
  - `template_threshold` (default ~0.6): minimum match score to accept.
  - `search_margin` (default ~0.5): search window expansion around last bbox, relative to bbox size.
- **Limitations:** Not scale-invariant (large changes in apparent brush size hurt). Best when the brush stays roughly the same size and lighting is stable.
- **Where it’s used:** `run_experimental_strategies.py --strategy template` (TemplateMatchPipeline).

### 7.4 `tracking/frame_diff.py`

- **Role:** Motion mask between previous and current (gray) frame; find largest moving contour **near last known bbox**. Output: **ROI hint** for next CNN call (e.g. center or bbox of motion blob). Used only on **tracking failure** (Layer 3).
- **API (example):** `update(frame)` → (roi_hint or None). If motion near last bbox → set “force CNN on next frame” and return hint; else return None. Pipeline uses hint to crop before CNN.
- **What to change:** To change sensitivity, adjust threshold on diff or contour area; to change “near”, adjust distance from last bbox.

### 7.5 `tracking/mediapipe_hand.py`

- **Role:** When ORB and frame_diff both fail, use **MediaPipe Hands** to get **wrist** position; use as CNN ROI center on next frame (re-init). Fires only on failure (Layer 4).
- **API (example):** `get_wrist_roi(frame)` → (x, y) or None. Pipeline forces CNN on next frame with this as center of crop.
- **What to change:** To use another landmark (e.g. index tip), change the landmark index; to skip MediaPipe on Pi if too slow, make it optional behind a flag.

### 7.6 `tracking/pipeline.py`

- **Role:** Single `process_frame(frame)` that implements the **three-layer stack** (CNN → ORB → frame_diff).
- **Flow:**
  1. **Layer 1 — CNN time?** If `frames_since_detection >= N` or not tracking (or forced): run detector (on ROI from frame_diff if any). If confident → init ORB, reset counters, return bbox. Else → failure, try next layer.
  2. **Layer 2 — ORB:** If tracking, run ORB update. If enough matches → return bbox (`method='orb'`). Else → Layer 3.
  3. **Layer 3 — Frame diff:** Compute motion mask, contour near last bbox. If found → set ROI hint, force CNN next frame, return None this frame (one-frame gap). Else → tracking remains lost until next CNN interval/force condition.
- **Key:** frame_diff only runs on failure; when tracking is good it adds no cost.
- **What to change:** To change detection interval, set N in constructor or config; to reorder layers (e.g. try frame_diff before ORB), change the order of if/else.

---

## 8. Session

### 8.1 `session/brushing_session.py`

- **Role:** Clean version of parent `core/brushing_session.py`: quadrants (UL, UR, LL, LR), timer (only when brush moving), face/mouth detection, session summary and visualization.
- **Preserve (from parent):** Min duration 120s, 30s per quadrant, motion threshold (~5 px), face cascade, mouth = bottom 40% of face, quadrant from brush center vs mouth center, `update(frame, brush_bbox)` → status, `get_session_summary()`, `visualize_status()`.
- **What to change:** Same as in §1.1 (duration, margin, face minSize). Optional: make face detector pluggable (e.g. MediaPipe face) without changing the rest of the API.

---

## 9. Single Entry Point: run.py

- **Role:** One script for laptop and Pi; display, headless, or benchmark.
- **Suggested CLI:**
  - `--model PATH` — path to .pth, .onnx, or .tflite (required for run/benchmark).
  - `--headless` — no GUI (Pi over SSH).
  - `--display` — use display (Pi HDMI or laptop).
  - `--runtime {onnx|tflite}` — force backend (default: auto from extension).
  - `--benchmark` — only run benchmark (FPS + accuracy), no session.
  - Optional: `--camera INDEX`, `--conf_threshold`, `--save_results PATH`, `--duration` (for session).
- **Behavior:**
  - Without `--benchmark`: init camera, load pipeline (detector + ORB + frame_diff), init session; each frame → pipeline.process_frame() → session.update() → optional display or headless print; on key/event start/stop session, save results.
  - With `--benchmark`: load model, run on test set or live stream, report FPS and metrics (reuse benchmark/evaluate logic).
- **What to change:** To add a new flag (e.g. `--no-mediapipe`), add parser and pass through to pipeline/session; to add another run mode, add a branch after parsing.

---

## 10. Extensibility and Conventions

- **Paths:** Prefer a single root (e.g. `data/` or `DATA_ROOT`) for all data paths; scripts take `--images`, `--annotations`, `--output` etc. so they can be pointed at any layout.
- **Model input size:** 416 for ResNet18, 224 for MobileNet; all preprocessing and export use the same size for a given backbone. Eval and benchmark accept any supported size from the model file or CLI.
- **YOLO format:** One label file per image; `class_id x_center y_center width height`; point annotations (0 0 0 0 or w=h=0) = negative. Keep this so all preprocessing and training stay compatible.
- **Output format:** Detection = 5 values (x, y, w, h, conf) normalized [0,1]. Session summary = JSON with duration_met, coverage_met, quadrant_times, overall_success.
- **Adding a new backbone:** Add in `model.py` + `train.py` (--backbone, --img_size); add export path if needed; benchmark and run.py work if model path and runtime are correct.
- **Adding a new tracking layer:** Implement the same “update(frame) → bbox or None” style; plug into `pipeline.py` in the right order (e.g. after ORB, before frame_diff).

---

**End of documentation.** For high-level workflow and quick start, see [README.md](README.md).
