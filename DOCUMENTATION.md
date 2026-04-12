# Complete Documentation for Toothbrush Detection System

---

## **Table of Contents**

1. [System Overview](#system-overview)
2. [Project Structure](#project-structure)
3. [Data Pipeline Scripts](#data-pipeline-scripts)
4. [Model Training Scripts](#model-training-scripts)
5. [PC Inference Scripts](#pc-inference-scripts)
6. [Raspberry Pi Deployment](#raspberry-pi-deployment)
7. [Performance Analysis](#performance-analysis)
8. [Troubleshooting Guide](#troubleshooting-guide)

---

## **System Overview**

This is a **hybrid ML + classical CV toothbrush detection system** designed to:
1. Detect toothbrushes in video frames using a trained CNN
2. Track the brush efficiently using template matching between CNN detections
3. Monitor brushing sessions (duration, quadrant coverage, motion)
4. Work on both PC (for development) and Raspberry Pi Zero 2 W (for deployment)

### **Key Innovation: Hybrid Tracking**

**Q: Does the code run the neural network every frame?**

**A: NO!** This is the key efficiency feature:

- **CNN Detection**: Runs every **60 frames** (~2 seconds at 30fps)
- **Template Matching**: Runs on the other **59 frames** (fast, ~15 FPS)
- **Performance**: Overall system maintains 12-15 FPS on Pi Zero 2 W

This hybrid approach gives you:
- ✅ Accuracy of deep learning (when CNN runs)
- ✅ Speed of classical CV (most of the time)
- ✅ Efficiency for resource-constrained devices

**How it works:**
```
Frame 1:   CNN Detection (slow, ~200ms)     → Initialize template
Frames 2-60: Template Matching (fast, ~15ms)  → Track using last template
Frame 61:  CNN Detection (slow, ~200ms)     → Update template
Frames 62-120: Template Matching...
```

See `detection_interval=60` in the tracker initialization.

---

## **Project Structure**

```
Toothbrushing_nn/
│
├── preprocessing/          # Data preparation pipeline
│   ├── video_to_frames.py
│   ├── dataset_manager.py
│   ├── augmentation.py
│   ├── split_dataset.py
│   ├── dataset.py
│   └── validate_annotations.py
│
├── models/                 # Model architecture & training
│   ├── brush_detector.py
│   ├── train.py
│   ├── evaluate.py
│   ├── export_to_onnx.py
│   ├── export_to_tflite.py
│   └── checkpoints/
│
├── tracking/               # Tracking algorithms
│   ├── feature_tracker.py     # Best for PC
│   ├── onnx_tracker.py        # For Pi (ONNX)
│   └── tflite_tracker.py      # For Pi (TFLite, fastest)
│
├── core/                   # Session management
│   └── brushing_session.py
│
├── data/                   # Datasets
│   ├── raw_videos/
│   ├── extracted_frames/
│   ├── annotations/
│   ├── augmented/
│   └── dataset/           # Final train/val/test split
│
├── pi_ml_deployment/       # Raspberry Pi package
│   ├── models/
│   ├── tracking/
│   ├── core/
│   ├── run_pi_ml.py       # With display
│   └── run_pi_headless.py # Without display
│
├── run_annotation.py       # Annotation tool
├── run_brushing_session.py # PC inference with GUI
└── requirements.txt
```

---

## **Data Pipeline Scripts**

### **1. `preprocessing/video_to_frames.py`**

**Purpose:** Extract frames from video files for annotation

**When to use:** At the very beginning when you have raw toothbrushing videos

**How to run:**
```bash
python preprocessing/video_to_frames.py \
    --video data/raw_videos/brushing_video1.mp4 \
    --output data/extracted_frames/ \
    --fps 5  # Extract 5 frames per second
```

**What it does:**
- Reads video file
- Extracts frames at specified FPS
- Saves as numbered images (frame_0001.jpg, frame_0002.jpg, etc.)
- Handles multiple video formats (mp4, avi, mov)

**Arguments:**
- `--video`: Path to input video
- `--output`: Where to save frames
- `--fps`: Frame extraction rate (default: 5)

---

### **2. `run_annotation.py`**

**Purpose:** GUI tool to annotate toothbrush locations in images

**When to use:** After extracting frames, before training

**How to run:**
```bash
python run_annotation.py \
    --images data/extracted_frames/ \
    --output data/annotations/
```

**What it does:**
- Opens GUI showing images one by one
- Click and drag to draw bounding box around toothbrush
- Press 'n' for next image, 'p' for previous
- Press 's' to save annotations
- Saves in YOLO format: `class x_center y_center width height`

**Keyboard shortcuts:**
- `n`: Next image
- `p`: Previous image
- `s`: Save current annotation
- `d`: Delete current annotation
- `q`: Quit

---

### **3. `preprocessing/dataset_manager.py`**

**Purpose:** Consolidate multiple annotation sources, remove duplicates

**When to use:** When you have images from multiple sources (different videos, different annotation sessions)

**How to run:**
```bash
python preprocessing/dataset_manager.py \
    --images data/extracted_frames/ \
    --annotations data/annotations/ \
    --output data/consolidated/
```

**What it does:**
- Scans all image folders
- Computes MD5 hash of each image
- Removes duplicate images (same content, different names)
- Copies unique images and their annotations to output folder
- Prints statistics about duplicates removed

**Why needed:** Prevents training on duplicate data which causes overfitting

---

### **4. `preprocessing/validate_annotations.py`**

**Purpose:** Check annotation quality, find errors

**When to use:** After annotation, before augmentation

**How to run:**
```bash
python preprocessing/validate_annotations.py \
    --images data/consolidated/images/ \
    --annotations data/consolidated/labels/
```

**What it does:**
- Checks for missing annotation files
- Validates bbox coordinates are in [0,1] range
- Finds point annotations (0 0.5 0.5 0.0 0.0) - these are negative samples
- Detects corrupted annotation files
- Reports statistics

**Output example:**
```
Total images: 1356
With annotations: 1356
Valid bboxes: 1200
Point annotations (negatives): 156
Errors: 0
```

---

### **5. `preprocessing/augmentation.py`**

**Purpose:** Generate augmented training data

**When to use:** After validation, before training

**How to run:**
```bash
python preprocessing/augmentation.py \
    --images data/consolidated/images/ \
    --annotations data/consolidated/labels/ \
    --output data/augmented/ \
    --count 5  # Generate 5 augmented versions per image
```

**What it does:**
- Applies geometric transforms (rotate, flip, scale)
- Applies color transforms (brightness, contrast, hue)
- Adds noise and blur
- Handles negative samples (images without toothbrush)
- Preserves bbox coordinates through transforms

**Augmentations applied:**
- Horizontal flip (50%)
- Random brightness/contrast (30%)
- Rotation (up to 15°)
- Gaussian blur (10%)
- Compression artifacts (10%)

**Why needed:** Increases dataset size 5-6x, improves model generalization

---

### **6. `preprocessing/split_dataset.py`**

**Purpose:** Split data into train/validation/test sets

**When to use:** After augmentation, before training

**How to run:**
```bash
python preprocessing/split_dataset.py \
    --images data/augmented/images/ \
    --annotations data/augmented/labels/ \
    --output data/dataset/ \
    --train_ratio 0.7 \
    --val_ratio 0.15 \
    --test_ratio 0.15
```

**What it does:**
- Groups augmented images by base name (keeps augmentations together)
- Splits into train/val/test preserving groups
- Maintains positive/negative sample ratio
- Creates directory structure:
  ```
  data/dataset/
  ├── train/
  │   ├── images/
  │   └── labels/
  ├── val/
  │   ├── images/
  │   └── labels/
  └── test/
      ├── images/
      └── labels/
  ```

**Split ratios:**
- Train: 70% (for learning)
- Validation: 15% (for hyperparameter tuning)
- Test: 15% (for final evaluation)

---

## **Model Training Scripts**

### **7. `models/brush_detector.py`**

**Purpose:** CNN model architecture definition

**When to use:** This is imported by training script, don't run directly

**What it contains:**

**ToothbrushDetector class:**
- Backbone: ResNet18 (pretrained on ImageNet)
- Head: Custom detection head
- Output: 5 values `[x_center, y_center, width, height, confidence]`

**DetectionLoss class:**
- Bbox loss (L1): For localization
- Confidence loss (BCE): For detection
- Handles negative samples (no toothbrush)

**Architecture:**
```
Input (3, 416, 416)
    ↓
ResNet18 Backbone
    ↓
Global Average Pool
    ↓
FC Layer → 5 outputs
```

---

### **8. `models/train.py`**

**Purpose:** Train the toothbrush detection model

**When to use:** After data preparation is complete

**How to run:**
```bash
python models/train.py \
    --train_images data/dataset/train/images/ \
    --train_annotations data/dataset/train/labels/ \
    --val_images data/dataset/val/images/ \
    --val_annotations data/dataset/val/labels/ \
    --epochs 100 \
    --batch_size 16 \
    --lr 0.001 \
    --device cuda
```

**What it does:**
- Loads training and validation datasets
- Initializes model with ResNet18 backbone
- Trains for specified epochs
- Saves best model based on validation loss
- Creates checkpoints every 10 epochs
- Logs to TensorBoard

**Training process:**
1. Forward pass: Predict bbox + confidence
2. Compute loss:
   - If toothbrush present: bbox loss + confidence loss (target=1.0)
   - If no toothbrush: confidence loss only (target=0.0)
3. Backward pass: Update weights
4. Validation: Every epoch
5. Early stopping: If no improvement for 10 epochs

**Output files:**
- `models/checkpoints/best_model.pth` - Best model
- `models/checkpoints/latest_checkpoint.pth` - Latest epoch
- `models/checkpoints/training_history.json` - Loss curves
- `runs/training/` - TensorBoard logs

**Monitor training:**
```bash
tensorboard --logdir=runs/training
# Open browser to http://localhost:6006
```

---

### **9. `models/evaluate.py`**

**Purpose:** Evaluate trained model on test set

**When to use:** After training completes

**How to run:**
```bash
python models/evaluate.py \
    --test_images data/dataset/test/images/ \
    --test_annotations data/dataset/test/labels/ \
    --checkpoint models/checkpoints/best_model.pth \
    --batch_size 16 \
    --conf_threshold 0.7 \
    --iou_threshold 0.5
```

**What it does:**
- Loads trained model
- Runs inference on test set
- Computes metrics:
  - **Precision**: Of detections, how many are correct?
  - **Recall**: Of ground truth objects, how many are detected?
  - **F1 Score**: Harmonic mean of precision and recall
  - **Average IoU**: Bbox localization accuracy

**Metrics explained:**
- **True Positive**: Detected brush, confidence >threshold, IoU >threshold
- **False Positive**: Detected brush, but wrong location or no brush there
- **False Negative**: Missed a brush that's actually there

**Output:**
```
Precision:  0.8750
Recall:     0.9100
F1 Score:   0.8923
Avg IoU:    0.7250

True Positives:  207
False Positives: 30
False Negatives: 21
```

**Saves:** `models/checkpoints/evaluation_results.json`

---

## **PC Inference Scripts**

### **10. `run_brushing_session.py`**

**Purpose:** Run complete brushing session with GUI on PC

**When to use:** For development, testing, demos on your computer

**How to run:**
```bash
python run_brushing_session.py \
    --model models/checkpoints/best_model.pth \
    --device cuda \
    --camera 0 \
    --save_results session_results.json
```

**What it does:**
- Opens webcam
- Runs hybrid tracker (feature-based for PC)
- Detects toothbrush
- Tracks brushing session:
  - Total duration (target: 120s)
  - Quadrant coverage (UL, UR, LL, LR - target: 30s each)
  - Motion detection (timer only increments when brush is moving)
- Shows real-time visualization with:
  - Brush bounding box
  - Timer and progress bar
  - Quadrant times
  - Current quadrant being brushed
- Saves session summary to JSON

**Controls:**
- **SPACEBAR**: Start/stop session
- **q**: Quit
- **r**: Reset tracker

**Session requirements:**
- Minimum duration: 120 seconds
- Each quadrant: 30 seconds minimum
- Brush must be moving (not just held still)

**Output example:**
```json
{
  "duration": 125.3,
  "duration_met": true,
  "quadrant_times": {
    "UL": 32.1,
    "UR": 31.5,
    "LL": 30.8,
    "LR": 30.9
  },
  "coverage_met": true,
  "overall_success": true
}
```

---

## **Raspberry Pi Deployment**

### **Model Conversion Scripts**

#### **11. `models/export_to_onnx.py`**

**Purpose:** Convert PyTorch model to ONNX format for Pi

**When to use:** After training, before Pi deployment

**How to run:**
```bash
python models/export_to_onnx.py \
    --checkpoint models/checkpoints/best_model.pth \
    --output models/brush_detector.onnx
```

**What it does:**
- Loads trained PyTorch model
- Exports to ONNX format (cross-platform ML format)
- Optimizes for inference
- Tests exported model
- Output: `models/brush_detector.onnx` (~44 MB)

**Why ONNX?**
- Works on ARM architecture (Raspberry Pi)
- Lighter than full PyTorch
- Supported by onnxruntime library

---

#### **12. `models/export_to_tflite.py`**

**Purpose:** Convert ONNX to TensorFlow Lite (fastest on Pi)

**When to use:** After ONNX export, for maximum Pi performance

**How to run:**
```bash
# First, convert ONNX to TFLite
onnx2tf -i models/brush_detector.onnx -o models/tflite_output

# Copy the float32 model
cp models/tflite_output/brush_detector_float32.tflite models/brush_detector.tflite
```

**What it does:**
- Converts ONNX → TensorFlow → TensorFlow Lite
- Creates optimized model for mobile/edge devices
- Output: `models/brush_detector.tflite` (~83 MB float32, ~42 MB float16)

**Why TFLite?**
- Optimized for ARM processors
- Faster than ONNX on Pi (~2-3x)
- Lower memory usage

**Performance comparison on Pi Zero 2 W:**
- TFLite: ~8-12 FPS (recommended)
- ONNX: ~3-5 FPS (backup)
- PyTorch: <1 FPS (not viable)

---

### **Raspberry Pi Scripts**

#### **13. `pi_ml_deployment/run_pi_ml.py`**

**Purpose:** Run tracker with display on Raspberry Pi

**When to use:** When Pi is connected to HDMI monitor or via VNC

**How to run:**
```bash
# On Raspberry Pi with display
cd ~/pi_ml_deployment

# For framebuffer (direct HDMI)
QT_QPA_PLATFORM=linuxfb python3 run_pi_ml.py

# Or for X11 (if desktop environment installed)
DISPLAY=:0 python3 run_pi_ml.py

# With options
QT_QPA_PLATFORM=linuxfb python3 run_pi_ml.py \
    --model models/brush_detector.tflite \
    --conf_threshold 0.7 \
    --save_results my_session.json
```

**What it does:**
- Auto-detects available ML runtime (TFLite or ONNX)
- Opens Pi Camera
- Runs hybrid tracker (CNN every 60 frames, template matching in between)
- Shows live video with:
  - Brush bounding box (green=CNN, cyan=template)
  - Session timer and progress
  - Quadrant coverage
  - FPS counter
- Saves session results

**Display modes:**
- `QT_QPA_PLATFORM=linuxfb`: Direct to framebuffer (best for headless Pi with HDMI)
- `DISPLAY=:0`: X11 display (needs desktop environment)
- No prefix: Default Qt (may not work on headless)

**Arguments:**
- `--model`: Path to model (auto-detected)
- `--runtime`: Force 'onnx' or 'tflite' (auto-detected by default)
- `--camera`: Camera index (default: 0)
- `--conf_threshold`: Detection confidence threshold (default: 0.85)
- `--save_results`: Output JSON file

**Current issue:** Display is small and in top center

**Fix for larger display:**

Update line ~200 in `run_pi_ml.py`:

```python
# BEFORE (current):
cv2.imshow('Pi ML Tracker', vis)

# AFTER (full screen):
cv2.namedWindow('Pi ML Tracker', cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty('Pi ML Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.imshow('Pi ML Tracker', vis)
```

Or resize the window:
```python
# At the start, after creating window
cv2.namedWindow('Pi ML Tracker', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Pi ML Tracker', 800, 600)  # Adjust size
cv2.imshow('Pi ML Tracker', vis)
```

---

#### **14. `pi_ml_deployment/run_pi_headless.py`**

**Purpose:** Run tracker without display (SSH mode)

**When to use:** When controlling Pi via SSH without display

**How to run:**
```bash
# On Raspberry Pi via SSH
cd ~/pi_ml_deployment

python3 run_pi_headless.py \
    --duration 120 \
    --save_results session_results.json
```

**What it does:**
- No GUI/display required
- Prints status to terminal every 2 seconds
- Shows:
  - Elapsed time
  - Current quadrant
  - Quadrant progress
  - Detection method
- Saves results to JSON

**Output example:**
```
Press ENTER to start session...
[ENTER]

✓ SESSION STARTED

[12s/120s] 10% | Quadrant: UL | tflite
  ✓ UL: 30s (100%)
    UR: 5s (17%)
    LL: 0s (0%)
    LR: 2s (7%)

[24s/120s] 20% | Quadrant: UR | template
  ✓ UL: 30s (100%)
  ✓ UR: 30s (100%)
    LL: 4s (13%)
    LR: 2s (7%)

...

✓ SESSION COMPLETE!
```

**Controls:**
- Program auto-starts on ENTER
- Ctrl+C to interrupt
- Auto-stops after duration or completion

---

## **Performance Analysis**

### **Neural Network Execution**

**Q: Does the current code detect and run neural network every frame?**

**A: NO - This is the KEY efficiency feature!**

**Tracking Strategy:**

```python
# In tracking/tflite_tracker.py (and onnx_tracker.py)

def __init__(self, detection_interval=60, ...):
    self.detection_interval = 60  # Run CNN every 60 frames

def process_frame(self, frame):
    self.frames_since_detection += 1
    
    # Only run CNN when needed
    need_detection = (
        not self.is_tracking or 
        self.frames_since_detection >= self.detection_interval
    )
    
    if need_detection:
        # CNN Detection (SLOW - ~200ms on Pi)
        bbox, conf = self._detect_with_tflite(frame)
        # Initialize template for tracking
        
    else:
        # Template Matching (FAST - ~15ms on Pi)
        bbox, conf = self._track_with_template(frame)
```

**Timeline example (30 FPS):**

| Frame | Action | Time | Method |
|-------|--------|------|--------|
| 1 | CNN Detection | ~200ms | TFLite |
| 2-60 | Template Match | ~15ms each | Classical CV |
| 61 | CNN Detection | ~200ms | TFLite |
| 62-120 | Template Match | ~15ms each | Classical CV |

**Performance breakdown:**
- **CNN runs**: 1 time per 60 frames = 1.67% of frames
- **Template runs**: 59 times per 60 frames = 98.33% of frames
- **Overall FPS**: ~12-15 FPS (vs <2 FPS if CNN every frame)

**Why this works:**
1. CNN gives accurate initial detection
2. Template matching tracks brush between CNN calls
3. Brush doesn't move drastically in 2 seconds
4. If tracking fails, CNN re-detects on next interval

**Adjusting detection interval:**
```python
# More frequent CNN (better tracking, slower)
tracker = TFLiteBrushTracker(
    detection_interval=30,  # Every 1 second
    ...
)

# Less frequent CNN (faster, may lose tracking)
tracker = TFLiteBrushTracker(
    detection_interval=90,  # Every 3 seconds
    ...
)
```

---

### **Tracking Statistics**

After running, you see:
```
tflite_detections: 7        # CNN ran 7 times
template_matches: 378       # Template ran 378 times
failures: 10                # Lost tracking 10 times
total_frames: 395
tflite_percentage: 1.77%    # CNN only 1.77% of the time!
```

This is PERFECT for resource-constrained devices!

---

## **Fix: Enlarge Display on HDMI**

### **Option 1: Full Screen Mode**

Edit `pi_ml_deployment/run_pi_ml.py`, find the display section (around line 200), and add:

```python
# BEFORE (current - small window):
cv2.imshow('Pi ML Tracker', vis)

# AFTER (full screen):
window_name = 'Pi ML Tracker'
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.imshow(window_name, vis)
```

### **Option 2: Specific Size**

```python
# Create resizable window
window_name = 'Pi ML Tracker'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 800, 600)  # Width x Height
cv2.moveWindow(window_name, 0, 0)  # Move to top-left
cv2.imshow(window_name, vis)
```

### **Option 3: Auto-fit to Monitor**

```python
import subprocess

# Get screen resolution
try:
    result = subprocess.run(['fbset'], capture_output=True, text=True)
    # Parse resolution from output
    # Create window to match
except:
    # Fallback to 800x600
    pass
```

### **Quick Fix Script**

```bash
cd ~/pi_ml_deployment

# Backup original
cp run_pi_ml.py run_pi_ml.py.backup

# Add full screen mode
sed -i "s/cv2.imshow('Pi ML Tracker', vis)/cv2.namedWindow('Pi ML Tracker', cv2.WND_PROP_FULLSCREEN)\n        cv2.setWindowProperty('Pi ML Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)\n        cv2.imshow('Pi ML Tracker', vis)/" run_pi_ml.py
```

---

## **Troubleshooting Guide**

### **"No face detected" / Quadrant = None**

**Problem:** Brush is detected but no quadrants are tracked

**Solutions:**
1. **Face detection failing:**
   - Ensure good lighting
   - Face should be clearly visible
   - Lower `minSize` in face detection:
     ```python
     faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))  # Was (100, 100)
     ```

2. **Brush not near mouth:**
   - Check mouth region is being detected correctly
   - Increase margin in `_is_near_mouth()`:
     ```python
     margin = max(mw, mh)  # Was max(mw, mh) // 2
     ```

3. **Debug mode:**
   ```bash
   # Use the debug script from earlier
   python3 run_pi_debug.py
   ```
   Look for:
   - Blue box (face)
   - Yellow box (mouth region)
   - Green box (brush)

---

### **Camera Not Found**

**Error:** `ERROR: Camera not found`

**Solutions:**

1. **Check camera is connected:**
   ```bash
   vcgencmd get_camera
   # Should show: supported=1 detected=1
   ```

2. **Enable camera in raspi-config:**
   ```bash
   sudo raspi-config
   # Interface Options → Camera → Enable
   sudo reboot
   ```

3. **Test camera directly:**
   ```bash
   libcamera-hello --qt-preview
   # Or older Pi:
   raspistill -o test.jpg
   ```

4. **Check video devices:**
   ```bash
   ls -l /dev/video*
   # Should see /dev/video0
   ```

5. **Try different camera backend:**
   ```python
   # In code, change:
   cap = cv2.VideoCapture(0, cv2.CAP_V4L2)  # Force V4L2
   ```

---

### **Display Issues**

**Problem:** "cannot connect to display" or no window appears

**Solutions:**

1. **For HDMI output:**
   ```bash
   export QT_QPA_PLATFORM=linuxfb
   python3 run_pi_ml.py
   ```

2. **For SSH with X forwarding:**
   ```bash
   # On PC:
   ssh -X pi@raspberrypi.local
   
   # On Pi:
   export DISPLAY=:0
   python3 run_pi_ml.py
   ```

3. **For headless (no display):**
   ```bash
   python3 run_pi_headless.py
   ```

4. **Check display variable:**
   ```bash
   echo $DISPLAY
   # Should show :0 or :1
   ```

---

### **Low FPS / Slow Performance**

**Problem:** FPS below 10 on Raspberry Pi

**Solutions:**

1. **Use TFLite (not ONNX):**
   ```bash
   # Ensure tflite-runtime is installed
   pip install tflite-runtime
   
   # Check it's being used
   python3 run_pi_ml.py
   # Should see: "✓ Detected runtime: TFLITE_RUNTIME"
   ```

2. **Increase detection interval:**
   ```python
   # In run_pi_ml.py, line ~100:
   tracker = TFLiteBrushTracker(
       detection_interval=90,  # Was 60, now every 3 seconds
       ...
   )
   ```

3. **Lower camera resolution:**
   ```python
   # Line ~120:
   cap.set(cv2.CAP_PROP_FRAME_WIDTH, 240)   # Was 320
   cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 180)  # Was 240
   ```

4. **Close other applications:**
   ```bash
   # Check CPU usage
   htop
   
   # Close unnecessary services
   sudo systemctl stop bluetooth
   ```

---

### **Model Not Found**

**Error:** `ERROR: Model not found: models/brush_detector.tflite`

**Solutions:**

1. **Check file exists:**
   ```bash
   ls -lh pi_ml_deployment/models/
   ```

2. **Re-copy from PC:**
   ```bash
   # On PC:
   scp models/brush_detector.tflite pi@raspberrypi.local:~/pi_ml_deployment/models/
   ```

3. **Use ONNX as backup:**
   ```bash
   python3 run_pi_ml.py --runtime onnx
   ```

---

## **Complete Workflow Summary**

### **Phase 1: Data Preparation (PC)**

```bash
# 1. Extract frames from videos
python preprocessing/video_to_frames.py --video data/raw_videos/*.mp4 --output data/extracted_frames/

# 2. Annotate images
python run_annotation.py --images data/extracted_frames/ --output data/annotations/

# 3. Consolidate datasets
python preprocessing/dataset_manager.py --output data/consolidated/

# 4. Validate annotations
python preprocessing/validate_annotations.py --images data/consolidated/images/ --annotations data/consolidated/labels/

# 5. Augment data
python preprocessing/augmentation.py --images data/consolidated/images/ --annotations data/consolidated/labels/ --output data/augmented/ --count 5

# 6. Split dataset
python preprocessing/split_dataset.py --images data/augmented/images/ --annotations data/augmented/labels/ --output data/dataset/
```

### **Phase 2: Training (PC with GPU)**

```bash
# 7. Train model
python models/train.py \
    --train_images data/dataset/train/images/ \
    --train_annotations data/dataset/train/labels/ \
    --val_images data/dataset/val/images/ \
    --val_annotations data/dataset/val/labels/ \
    --epochs 100 \
    --batch_size 16 \
    --device cuda

# 8. Monitor training
tensorboard --logdir=runs/training

# 9. Evaluate model
python models/evaluate.py \
    --test_images data/dataset/test/images/ \
    --test_annotations data/dataset/test/labels/ \
    --checkpoint models/checkpoints/best_model.pth
```

### **Phase 3: PC Inference (Testing)**

```bash
# 10. Test on PC
python run_brushing_session.py \
    --model models/checkpoints/best_model.pth \
    --device cuda \
    --camera 0
```

### **Phase 4: Pi Deployment**

```bash
# 11. Convert model (PC)
python models/export_to_onnx.py
onnx2tf -i models/brush_detector.onnx -o models/tflite_output
cp models/tflite_output/brush_detector_float32.tflite models/brush_detector.tflite

# 12. Package for Pi (PC)
tar -czf pi_ml_deployment.tar.gz pi_ml_deployment/

# 13. Transfer to Pi (PC)
scp pi_ml_deployment.tar.gz pi@raspberrypi.local:~

# 14. Setup on Pi
ssh pi@raspberrypi.local
tar -xzf pi_ml_deployment.tar.gz
cd pi_ml_deployment
pip install tflite-runtime

# 15. Run on Pi
QT_QPA_PLATFORM=linuxfb python3 run_pi_ml.py
```

---

## **Hand-Gesture + CNN Integration (Laptop)**

### **Overview**

The `hand-gesture-recognition-using-onnx/` module combines ONNX hand landmark tracking with the v3 CNN toothbrush detector. This gives accurate brush orientation and tooth zone classification from hand pose, gated by CNN confirmation that a toothbrush is actually present.

### **How to run**

```bash
cd hand-gesture-recognition-using-onnx
source .venv/bin/activate   # or create venv and pip install -r requirements.txt
python app.py
```

### **Brush Gate State Machine**

The system uses a two-state gate to ensure tracking only activates when a toothbrush is in the user's hand:

| State | CNN behavior | Session timer | Display |
|-------|-------------|---------------|---------|
| **SCANNING** | Runs every frame | Paused | "SCANNING — looking for toothbrush..." |
| **TRACKING** | Re-verifies every ~90 frames | Active (if hand moving) | Zone, motion, grip, brush overlay |

**Transition SCANNING → TRACKING:** CNN detects brush with confidence above threshold AND brush bounding box overlaps a detected hand.

**Transition TRACKING → SCANNING:** CNN fails to find brush overlapping a hand for 3 consecutive re-checks.

### **Key components**

| Component | File | Purpose |
|-----------|------|---------|
| Brush gate + main loop | `app.py` | State machine, integration of all subsystems |
| Grip classifier | `utils/toothbrush_tracking.py` | Detects gripping pose from finger curl + spread |
| Brush position estimator | `utils/toothbrush_tracking.py` | Estimates brush shaft/head from MCP knuckle line |
| Zone classifier | `utils/toothbrush_tracking.py` | Maps tilt/swing/roll to 6 tooth zones |
| Motion classifier | `utils/toothbrush_tracking.py` | Detects brushing motion pattern (circular, vertical, etc.) |
| ADA session monitor | `utils/brushing_session.py` | 2-min timer, per-zone dwell, fault detection |
| HUD + dashboard | `utils/hud.py` | Live overlay, dashboard window, session report |
| CNN detector | `utils/toothbrush_cnn_detector.py` | ONNX/TFLite toothbrush detection |
| v3 tracking pipeline | `../toothbrush_v3/tracking/pipeline.py` | Full v3 pipeline (imported) |

### **Platform warning**

This pipeline runs 3 neural networks per frame and is **not viable on RPi Zero 2W** (~1-2 FPS). Use for laptop development only. For Pi deployment, use `v3_pi/`.
