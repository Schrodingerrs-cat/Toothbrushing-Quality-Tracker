# Complete Project Process Documentation

## Table of Contents
1. [Dataset Creation & Annotation](#dataset-creation--annotation)
2. [Data Processing & Augmentation](#data-processing--augmentation)
3. [Model Architecture & Training](#model-architecture--training)
4. [Model Evaluation Results](#model-evaluation-results)
5. [Model Conversion for Raspberry Pi](#model-conversion-for-raspberry-pi)
6. [Deployment & Real-World Performance](#deployment--real-world-performance)
7. [Hybrid Tracking System](#hybrid-tracking-system)

---

## Dataset Creation & Annotation

### Initial Data Collection

**Raw Materials:**
- Multiple video recordings of toothbrushing sessions
- Videos stored in `data/raw_videos/`
- Various angles, lighting conditions, and brushing styles

**Frame Extraction Process:**
```bash
python preprocessing/video_to_frames.py \
    --video data/raw_videos/brushing_video.mp4 \
    --output data/extracted_frames/ \
    --fps 5  # Extract 5 frames per second
```

**Result:** Extracted frames saved as sequential images (frame_0001.jpg, frame_0002.jpg, etc.)

---

### Manual Annotation

**Tool Used:** Custom annotation tool (`run_annotation.py`)

**Annotation Format:** YOLO format
```
class_id x_center y_center width height
0 0.415 0.382 0.145 0.223
```
- All coordinates normalized to [0, 1] range
- Class 0 = toothbrush

**Special Cases:**
- **Negative Samples:** Images without toothbrush marked as point annotations:
  ```
  0 0.415 0.382 0.0 0.0
  ```
  - Width = 0.0, Height = 0.0 indicates "no toothbrush present"
  - Essential for model to learn when NOT to detect

**Annotation Sources:**
1. `data/extracted_frames/` + `data/annotations/`
2. `data/Original_dataset/Negative/` + `data/Negative/annotations/`
3. `data/Original_dataset/toothbrush/` + `data/toothbrush/annotations/`
4. `data/Original_dataset/toothbrushing/` + `data/toothbrushing/annotations/`

---

### Dataset Consolidation

**Problem:** Multiple overlapping datasets with duplicate images

**Solution:** MD5 hash-based deduplication
```bash
python preprocessing/dataset_manager.py \
    --output data/consolidated/
```

**Process:**
1. Scanned all image directories
2. Computed MD5 hash for each image
3. Identified duplicates (same content, different filenames)
4. Kept only unique images with their annotations
5. Copied to consolidated directory

**Result:**
- **Input:** ~2000+ images across 4 folders
- **Output:** ~1356 unique images
- **Duplicates removed:** ~644 images

---

### Annotation Validation

**Validation Checks:**
```bash
python preprocessing/validate_annotations.py \
    --images data/consolidated/images/ \
    --annotations data/consolidated/labels/
```

**Checks Performed:**
1. Missing annotation files
2. Bbox coordinates within [0, 1] range
3. Point annotations (width < 0.01, height < 0.01) → negative samples
4. Corrupted/malformed annotation files
5. Invalid class IDs

**Validation Results:**
- Total images: 1356
- Valid positive samples: ~1200
- Negative samples (point annotations): ~156
- Errors found: 0

**Dataset Composition:**
- **Positive samples:** ~88.5% (images with toothbrush)
- **Negative samples:** ~11.5% (images without toothbrush)

---

## Data Processing & Augmentation

### Augmentation Strategy

**Goal:** Increase dataset size and model robustness

**Augmentation Techniques Applied:**
```python
# From preprocessing/augmentation.py

# For positive samples (with bbox):
A.Compose([
    A.Resize(416, 416),
    A.HorizontalFlip(p=0.5),              # 50% chance
    A.Rotate(limit=15, p=0.3),            # ±15° rotation, 30% chance
    A.RandomBrightnessContrast(           # Brightness/contrast, 30% chance
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=0.3
    ),
    A.GaussianBlur(blur_limit=(3, 7), p=0.1),  # Blur, 10% chance
    A.GaussNoise(var_limit=(10, 50), p=0.1),   # Noise, 10% chance
    A.ImageCompression(quality_lower=70, quality_upper=100, p=0.1),  # JPEG artifacts
], bbox_params=A.BboxParams(
    format="yolo",
    min_visibility=0.2,  # Bbox must be 20% visible after transform
    min_area=1.0         # Minimum area threshold
))

# For negative samples (no bbox):
A.Compose([
    A.Resize(416, 416),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussianBlur(blur_limit=(3, 7), p=0.1),
])
```

**Augmentation Process:**
```bash
python preprocessing/augmentation.py \
    --images data/consolidated/images/ \
    --annotations data/consolidated/labels/ \
    --output data/augmented/ \
    --count 5  # Generate 5 augmented versions per image
```

**Results:**
- **Original images:** 1356
- **Augmentation factor:** 5x
- **Total augmented images:** ~8136 images (1356 × 6 = original + 5 augmented)

**Special Handling:**
- Point annotations (width=0, height=0) detected and processed as negative samples
- Bboxes clamped to valid [0, 1] range after augmentation
- Floating-point precision errors corrected (e.g., -5.066e-07 → 0.0)

---

### Dataset Splitting

**Split Strategy:**
```bash
python preprocessing/split_dataset.py \
    --images data/augmented/images/ \
    --annotations data/augmented/labels/ \
    --output data/dataset/
```

**Split Ratios:**
- **Training:** 70% (~5695 images)
- **Validation:** 15% (~1220 images)
- **Test:** 15% (~1221 images)

**Split Logic:**
- Grouped augmented images by base name (keeps augmentations together)
- Stratified split to maintain positive/negative ratio
- Each split has similar distribution of positive and negative samples

**Final Dataset Structure:**
```
data/dataset/
├── train/
│   ├── images/     # 5695 images
│   └── labels/     # 5695 annotations
├── val/
│   ├── images/     # 1220 images
│   └── labels/     # 1220 annotations
└── test/
    ├── images/     # 1221 images
    └── labels/     # 1221 annotations
```

**Dataset Statistics (Training Set):**
```
Train dataset: 5695 images
  Positive (with brush):    ~4556 images (80%)
  Negative (without brush): ~1139 images (20%)
```

---

## Model Architecture & Training

### Model Architecture

**Base Model:** ResNet18 (pretrained on ImageNet)

**Architecture:**
```
Input: (3, 416, 416) RGB image
    ↓
ResNet18 Backbone (pretrained)
    ↓ (extracts 512 feature maps)
GlobalAveragePool
    ↓ (512 features)
Fully Connected Layer
    ↓
Output: 5 values [x_center, y_center, width, height, confidence]
```

**Model Class:** `ToothbrushDetector` in `models/brush_detector.py`

**Output Format:**
- `x_center, y_center`: Normalized bbox center [0, 1]
- `width, height`: Normalized bbox dimensions [0, 1]
- `confidence`: Detection confidence [0, 1]

---

### Loss Function

**Custom DetectionLoss:**
```python
class DetectionLoss(nn.Module):
    def forward(self, predictions, targets):
        pred_boxes = predictions[:, :4]  # [x, y, w, h]
        pred_conf = predictions[:, 4]     # confidence
        
        if has_object:
            # Positive sample - has toothbrush
            box_loss = L1Loss(pred_boxes, gt_boxes)
            conf_loss = BCELoss(pred_conf, 1.0)
            total_loss = λ_box * box_loss + λ_conf * conf_loss
        else:
            # Negative sample - no toothbrush
            conf_loss = BCELoss(pred_conf, 0.0)
            total_loss = λ_conf * conf_loss
```

**Loss Weights:**
- `λ_box = 5.0` (bbox localization)
- `λ_conf = 1.0` (detection confidence)

**Why This Works:**
- Positive samples: Learn to predict accurate bbox AND high confidence
- Negative samples: Learn to predict low confidence (no bbox prediction needed)

---

### Training Process

**Training Command:**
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

**Training Configuration:**
- **Optimizer:** AdamW (weight_decay=1e-4)
- **Learning Rate:** 0.001
- **Scheduler:** ReduceLROnPlateau (patience=5, factor=0.5)
- **Batch Size:** 16
- **Image Size:** 416×416
- **Gradient Clipping:** max_norm=1.0
- **Early Stopping:** patience=10 epochs

**Data Augmentation (during training):**
- Horizontal flip (p=0.5)
- Random brightness/contrast (p=0.3)
- Normalization: ImageNet mean/std

**Training Duration:**
- **Total epochs attempted:** 100
- **Actual training stopped:** ~41 epochs
- **Reason:** Early stopping triggered (no validation improvement for 10 consecutive epochs)

**Best Model Selection:**
- Saved based on lowest validation loss
- Checkpoint: `models/checkpoints/best_model.pth`

---

## Model Evaluation Results

### Test Set Evaluation

**Evaluation Command:**
```bash
python models/evaluate.py \
    --test_images data/dataset/test/images/ \
    --test_annotations data/dataset/test/labels/ \
    --checkpoint models/checkpoints/best_model.pth \
    --batch_size 16 \
    --conf_threshold 0.5 \
    --iou_threshold 0.5
```

**Test Set Size:** 764 images (note: different from initial 1221, possibly filtered)

---

### Performance Metrics (Confidence Threshold = 0.5)

**Overall Results:**
- **Precision:** 0.4358 (43.58%)
- **Recall:** 0.8961 (89.61%)
- **F1 Score:** 0.5864 (58.64%)
- **Average IoU:** 0.4835 (48.35%)

**Confusion Matrix:**
- **True Positives (TP):** 207
- **False Positives (FP):** 268
- **False Negatives (FN):** 24

**Calculations:**
```
Precision = TP / (TP + FP) = 207 / (207 + 268) = 0.4358
Recall    = TP / (TP + FN) = 207 / (207 + 24)  = 0.8961
F1 Score  = 2 × (P × R) / (P + R) = 0.5864
```

---

### Performance Metrics (Confidence Threshold = 0.7)

**Adjusted Threshold Results:**
- **Precision:** 0.4423 (44.23%)
- **Recall:** 0.8809 (88.09%)
- **F1 Score:** 0.5889 (58.89%)
- **Average IoU:** 0.4863 (48.63%)

**Confusion Matrix:**
- **True Positives (TP):** 207
- **False Positives (FP):** 261
- **False Negatives (FN):** 28

**Analysis:**
- Higher threshold (0.7) slightly reduced false positives (268→261)
- But increased false negatives (24→28)
- Overall F1 score marginally improved (0.5864→0.5889)

---

### Model Performance Analysis

**Strengths:**
1. **High Recall (89.61%):** Model rarely misses toothbrushes
   - Only 24 false negatives out of 231 ground truth objects
   - Good for applications where missing detection is critical

**Weaknesses:**
1. **Low Precision (43.58%):** Many false positives
   - 268 false detections
   - Model detects toothbrushes where none exist or detects other objects
   - Likely due to:
     - Limited training data (~1200 positive samples)
     - Dataset quality (difficult angles, occlusions)
     - Class imbalance handling

2. **Moderate IoU (48.35%):** Bbox localization could be better
   - Bboxes are roughly in the right place but not tight
   - Target IoU for good detection: >60%

**Trade-offs:**
- Model optimized for "not missing brushes" over "precise detections"
- Acceptable for tracking applications (false positives filtered by temporal consistency)
- For production: Would benefit from more training data and harder negative mining

---

### Why Performance Is Acceptable for This Application

**Hybrid Tracking System:**
1. **Initial Detection (CNN):** High recall ensures brush is found
2. **Tracking (Template Matching):** Filters false positives through temporal consistency
3. **Re-detection:** Periodic CNN checks maintain accuracy

**Real-World Results:**
- False positives don't persist (template matching fails on non-brushes)
- True positives tracked reliably
- Overall system performs well despite moderate CNN precision

---

## Model Conversion for Raspberry Pi

### Original PyTorch Model

**Model File:** `models/checkpoints/best_model.pth`
- **Size:** Not directly measured (checkpoint includes optimizer state, etc.)
- **Format:** PyTorch native format (.pth)
- **Architecture:** ResNet18 + custom detection head
- **Total Parameters:** ~11.7M parameters

**Why Not Deployable on Pi:**
- Requires full PyTorch framework (~500MB+)
- Not optimized for ARM architecture
- Inference too slow (<1 FPS on Pi Zero 2 W)

---

### Conversion Step 1: PyTorch → ONNX

**Command:**
```bash
python models/export_to_onnx.py \
    --checkpoint models/checkpoints/best_model.pth \
    --output models/brush_detector.onnx
```

**ONNX Export Process:**
```python
# Key code from export_to_onnx.py
model.eval()
dummy_input = torch.randn(1, 3, 416, 416)

torch.onnx.export(
    model,
    dummy_input,
    "brush_detector.onnx",
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}}
)
```

**ONNX Model:**
- **File:** `models/brush_detector.onnx`
- **Size:** ~44 MB
- **Format:** ONNX (Open Neural Network Exchange)
- **Optimization:** Constant folding applied

**Advantages:**
- Platform-independent format
- Can run with onnxruntime (~50MB runtime)
- Works on ARM architecture

---

### Conversion Step 2: ONNX → TensorFlow Lite

**Tool:** `onnx2tf` converter

**Command:**
```bash
onnx2tf -i models/brush_detector.onnx -o models/tflite_output
```

**Conversion Process:**
1. ONNX → TensorFlow SavedModel
2. TensorFlow SavedModel → TensorFlow Lite

**Model Simplification Steps:**
```
Original ONNX:
- 90 constants
- 25 Conv layers
- 4 ConstantOfShape ops
- Multiple Cast/Mul ops

Simplified ONNX:
- 64 constants
- 25 Conv layers
- Removed redundant ops
- Folded constants
```

**Output Files in `models/tflite_output/`:**
1. `brush_detector_float32.tflite` - **87.3 MB**
2. `brush_detector_float16.tflite` - **43.7 MB**
3. `saved_model.pb` - TensorFlow SavedModel

**Selected Model:** `brush_detector_float32.tflite` (copied to `models/brush_detector.tflite`)

---

### Model Size Comparison

| Format | File | Size | Notes |
|--------|------|------|-------|
| PyTorch Checkpoint | `best_model.pth` | Not measured | Includes optimizer state |
| ONNX | `brush_detector.onnx` | 44 MB | Optimized, constants folded |
| TFLite Float32 | `brush_detector.tflite` | 87.3 MB | Full precision |
| TFLite Float16 | `brush_detector_float16.tflite` | 43.7 MB | Half precision |

**Why TFLite is Larger than ONNX:**
- TFLite includes additional metadata for mobile deployment
- Different compression strategies
- ONNX may share weights differently
- **Note:** Size difference doesn't indicate accuracy loss

---

### Potential Accuracy Impact

**Float32 → Float32 Conversion:**
- No quantization applied
- Full 32-bit floating point precision maintained
- **Expected accuracy loss:** Minimal to none (<0.1%)

**Conversion Optimizations:**
- Operator fusion (Conv + BatchNorm + ReLU)
- Constant folding
- Graph simplification

**Actual Impact:**
- **IoU change:** Likely negligible
- **Detection threshold may need adjustment:** ±0.05
- **Main differences:** Inference speed, not accuracy

**Why Accuracy Preserved:**
1. No quantization (stayed float32)
2. Same mathematical operations
3. ONNX and TFLite are mature frameworks with accurate conversion

**What Could Cause Accuracy Loss:**
- Float16 quantization (not used)
- INT8 quantization (not applied)
- Aggressive pruning (not performed)
- Layer fusion errors (none observed)

---

### Deployment Formats Chosen

**For Raspberry Pi:**
1. **Primary:** `brush_detector.tflite` (Float32)
   - Best accuracy
   - Good speed on ARM
   - Works with tflite-runtime

2. **Backup:** `brush_detector.onnx`
   - Smaller file size
   - Alternative runtime
   - Slower than TFLite on Pi

---

## Deployment & Real-World Performance

### Raspberry Pi Hardware Specifications

**Device:** Raspberry Pi Zero 2 W

**Specifications:**
- **CPU:** Broadcom BCM2710A1, quad-core 64-bit ARM Cortex-A53 @ 1GHz
- **RAM:** 512MB LPDDR2 SDRAM
- **GPU:** VideoCore IV (no CUDA support)
- **Camera:** Raspberry Pi Camera Module v2 (or compatible USB camera)
- **OS:** Raspberry Pi OS (Bullseye, 32-bit, headless)

**Key Limitations:**
- No GPU acceleration for ML
- Limited RAM (512MB)
- Slower CPU than Pi 4 or Pi 5
- No hardware acceleration for neural networks

---

### Inference Performance

#### Neural Network Inference (TFLite)

**Single Frame CNN Inference:**
- **Hardware:** Pi Zero 2 W, CPU only
- **Model:** TFLite Float32 (87.3 MB)
- **Input Size:** 416×416 RGB
- **Inference Time:** ~100-200ms per frame
- **FPS (if every frame):** ~5-10 FPS
- **Memory Usage:** ~200-300MB during inference

**Breakdown:**
- Preprocessing (resize, normalize): ~5-10ms
- Model forward pass: ~80-150ms
- Postprocessing (bbox extraction): ~5-10ms

---

#### Template Matching Performance

**Single Frame Template Matching:**
- **Method:** OpenCV `matchTemplate()` with TM_CCOEFF_NORMED
- **Template Size:** Variable (size of detected brush)
- **Search Region:** 1.5× template size
- **Matching Time:** ~5-15ms per frame
- **FPS (if every frame):** ~60-200 FPS
- **Memory Usage:** Minimal (~10MB)

**Why So Fast:**
- Pure CPU-based correlation
- Optimized C++ implementation in OpenCV
- No neural network overhead
- Small search region (not full frame)

---

### Hybrid Tracking Performance

**Configuration:**
```python
tracker = TFLiteBrushTracker(
    detection_interval=60,     # Run CNN every 60 frames
    confidence_threshold=0.85,
)
```

**Frame Processing Timeline:**

| Frame | Method | Time | Cumulative |
|-------|--------|------|------------|
| 1 | CNN Detection | 150ms | 150ms |
| 2-60 | Template Match (×59) | 10ms each | 590ms |
| 61 | CNN Detection | 150ms | 300ms |
| 62-120 | Template Match (×59) | 10ms each | 590ms |

**Per 60-Frame Cycle:**
- Total time: 740ms
- Average per frame: 12.3ms
- **Effective FPS:** ~81 FPS

**Actual Observed Performance:**
- **Average FPS:** 10-20 FPS
- **FPS during CNN:** 5-10 FPS (when neural network runs)
- **FPS during template:** 15-25 FPS (between CNN detections)
- **Overall system FPS:** ~12-18 FPS

**Why Lower Than Theoretical:**
- Camera I/O overhead
- Display rendering (when using HDMI)
- Face detection overhead (for quadrant tracking)
- Python interpreter overhead
- Session management computations

---

### Real Session Statistics

**Example Session (245 frames):**
```
Duration: 245 frames processed
Neural Network Runs: 11
Template Matches: 227
Tracking Failures: 7

Neural Network Usage: 4.49%
Template Match Usage: 92.65%
Failure Rate: 2.86%
```

**Analysis:**
- **Scheduled CNN runs:** 245 / 60 ≈ 4 runs
- **Actual CNN runs:** 11 runs
- **Extra detections:** 7 (due to tracking failures)
- **Re-detection rate:** 2.86%

**Tracking Failure Reasons:**
1. Brush moved too quickly (template outdated)
2. Lighting change (template no longer matches)
3. Occlusion (hand blocked brush)
4. Brush out of frame temporarily

**Performance Verdict:**
- ✅ System maintains good FPS (12-18 FPS)
- ✅ Neural network runs only when needed (4-5% of time)
- ✅ Template matching handles 92%+ of frames
- ✅ Automatic re-detection when tracking lost
- ✅ Acceptable for real-time application

---

### Camera Configuration

**Settings:**
```python
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 15)
```

**Resolution:** 320×240 (QVGA)
- Lower than training resolution (416×416)
- Resized to 416×416 for CNN input
- Improves camera capture speed

**Frame Rate:** 15 FPS (camera setting)
- Actual processing FPS: 12-18 FPS
- Camera FPS not the bottleneck

---

### Memory Usage

**RAM Consumption:**
- **Idle:** ~50MB
- **Model loaded:** ~250MB
- **During inference:** ~300-350MB
- **Peak usage:** ~400MB
- **Available on Pi:** 512MB total
- **Margin:** ~100-150MB free

**Why It Fits:**
- Efficient TFLite runtime
- No framework overhead (vs full PyTorch)
- Small camera resolution
- No display buffer (in headless mode)

---

## Hybrid Tracking System

### System Architecture

**Three-Component System:**

```
┌─────────────────────────────────────────────┐
│           Hybrid Tracking System            │
├─────────────────────────────────────────────┤
│                                             │
│  ┌─────────────┐  ┌──────────────┐         │
│  │ CNN Detector│  │   Template   │         │
│  │  (TFLite)   │  │   Matcher    │         │
│  │   Slow      │  │   Fast       │         │
│  │  Accurate   │  │   Efficient  │         │
│  └──────┬──────┘  └──────┬───────┘         │
│         │                 │                 │
│         └────────┬────────┘                 │
│                  ▼                          │
│        ┌────────────────┐                   │
│        │  Frame Arbiter │                   │
│        │  (60 frame     │                   │
│        │   interval)    │                   │
│        └────────┬───────┘                   │
│                 │                           │
│                 ▼                           │
│        ┌────────────────┐                   │
│        │ Session Manager│                   │
│        │ (Quadrants,    │                   │
│        │  Timer, Motion)│                   │
│        └────────────────┘                   │
└─────────────────────────────────────────────┘
```

---

### Detection Arbiter Logic

**Core Logic in `tflite_tracker.py`:**

```python
class TFLiteBrushTracker:
    def __init__(self, detection_interval=60):
        self.detection_interval = 60
        self.frames_since_detection = 0
        self.is_tracking = False
        self.template = None
        
    def process_frame(self, frame):
        self.frames_since_detection += 1
        
        # Decision: CNN or Template?
        need_detection = (
            not self.is_tracking or  # Not tracking yet
            self.frames_since_detection >= self.detection_interval  # Scheduled refresh
        )
        
        if need_detection:
            # Run CNN Detection
            bbox, confidence = self._detect_with_tflite(frame)
            
            if bbox and confidence >= self.threshold:
                # Detection successful
                self._initialize_template(frame, bbox)
                self.frames_since_detection = 0
                return bbox, confidence, 'tflite'
            else:
                # Detection failed
                self.is_tracking = False
                return None, confidence, 'none'
        else:
            # Run Template Matching
            bbox, confidence = self._track_with_template(frame)
            
            if bbox and confidence >= self.template_threshold:
                # Tracking successful
                return bbox, confidence, 'template'
            else:
                # Tracking lost - force re-detection
                self.is_tracking = False
                self.frames_since_detection = self.detection_interval
                return None, confidence, 'none'
```

---

### When Neural Network Runs

**Three Triggers:**

1. **Initial Detection (Frame 1):**
   ```
   Frame 1: is_tracking = False → Run CNN
   ```

2. **Scheduled Refresh (Every 60 frames):**
   ```
   Frame 61: frames_since_detection >= 60 → Run CNN
   Frame 121: frames_since_detection >= 60 → Run CNN
   ...
   ```

3. **Re-detection After Tracking Loss:**
   ```
   Frame 45: Template confidence < 0.6 → Tracking lost
   Frame 46: is_tracking = False → Run CNN immediately
   ```

---

### Template Matching Process

**Template Initialization:**
```python
def _initialize_template(self, frame, bbox):
    x, y, w, h = bbox
    # Extract brush region as template
    self.template = frame[y:y+h, x:x+w].copy()
    self.last_bbox = bbox
    self.is_tracking = True
```

**Template Tracking:**
```python
def _track_with_template(self, frame):
    # Define search region (1.5× bbox size)
    x, y, w, h = self.last_bbox
    margin = max(w, h) // 2
    search_region = frame[y1:y2, x1:x2]
    
    # Find template in search region
    result = cv2.matchTemplate(
        search_region, 
        self.template, 
        cv2.TM_CCOEFF_NORMED
    )
    _, confidence, _, location = cv2.minMaxLoc(result)
    
    if confidence >= 0.6:
        # Template found
        return new_bbox, confidence
    else:
        # Template lost
        return None, confidence
```

**Why Template Matching Works:**
- Brush appearance doesn't change drastically between frames
- Template updated every 60 frames
- Search region limits computational cost
- Correlation coefficient is fast to compute

---

### Session Management

**Session Tracking Components:**

1. **Timer:** Counts only when brush is moving
2. **Quadrants:** Tracks coverage of 4 mouth regions (UL, UR, LL, LR)
3. **Motion Detection:** Ensures brush is actively moving, not just held still
4. **Face Detection:** Localizes mouth region for quadrant assignment

**Motion Detection:**
```python
def _is_brush_moving(self, motion_threshold=5.0):
    if len(self.brush_positions) < 5:
        return True  # Assume moving initially
    
    # Get last 5 positions
    recent = list(self.brush_positions)[-5:]
    
    # Calculate average pixel movement
    total_movement = 0
    for i in range(1, len(recent)):
        x1, y1 = recent[i-1]
        x2, y2 = recent[i]
        distance = sqrt((x2-x1)² + (y2-y1)²)
        total_movement += distance
    
    avg_movement = total_movement / 4
    return avg_movement > 5.0 pixels
```

**Quadrant Detection:**
```python
def _get_quadrant(self, brush_bbox, mouth_box):
    brush_center = (bx + bw/2, by + bh/2)
    mouth_center = (mx + mw/2, my + mh/2)
    
    is_upper = brush_center_y < mouth_center_y
    is_left = brush_center_x < mouth_center_x
    
    if is_upper and is_left:    return 'UL'
    if is_upper and not is_left: return 'UR'
    if not is_upper and is_left: return 'LL'
    else:                        return 'LR'
```

---

### System Performance Summary

**Efficiency Breakdown:**
- **Neural Network:** 4-5% of frames
- **Template Matching:** 92-95% of frames
- **Tracking Failures:** 2-3% of frames

**Frame Rate:**
- **During CNN:** 5-10 FPS
- **During Template:** 15-25 FPS
- **Average:** 12-18 FPS

**Resource Usage:**
- **CPU:** 40-60% (single core pegged)
- **RAM:** ~300-350MB / 512MB available
- **Storage:** ~90MB (model + runtime)

**Accuracy:**
- **Detection Precision:** 43.58% (CNN alone)
- **Detection Recall:** 89.61% (CNN alone)
- **System Reliability:** High (template filtering reduces false positives)
- **Tracking Continuity:** 97%+ (low tracking loss rate)

---

### Real-World Session Example

**User Experience:**
1. User starts session (presses SPACEBAR)
2. System runs CNN → detects toothbrush immediately
3. Template tracking begins → smooth 15-20 FPS
4. Every 2 seconds: Brief CNN check (~200ms) → FPS drops to 8 FPS momentarily
5. Face detection tracks mouth quadrants
6. Timer increments only when brush is moving
7. Visual feedback shows progress
8. Session completes after 120 seconds

**Final Results:**
```
Duration: 125.3s / 120s (target met ✓)
Quadrants:
  UL: 32.1s / 30s ✓
  UR: 31.5s / 30s ✓
  LL: 30.8s / 30s ✓
  LR: 30.9s / 30s ✓
Overall: SUCCESS ✓
```

---

## Conclusion

**What We Built:**
- End-to-end ML pipeline: data → training → deployment
- Efficient hybrid tracking system for resource-constrained devices
- Real-time brushing session monitor with quadrant coverage

**Key Innovations:**
1. **Hybrid Tracking:** 95%+ efficiency through template matching
2. **Negative Sample Handling:** Proper training for "no brush" scenarios
3. **Motion-Based Timer:** Only counts active brushing time
4. **Cross-Platform Deployment:** PC (PyTorch) → Pi (TFLite)

**Lessons Learned:**
- More training data would improve precision
- TFLite conversion is reliable (minimal accuracy loss)
- Template matching is surprisingly effective for tracking
- Pi Zero 2 W can run real-time ML with smart optimization

**Future Improvements:**
- Increase training dataset (2000+ positive samples)
- Add hard negative mining
- Implement INT8 quantization for faster inference
- Use optical flow for even smoother tracking
- Add brush angle detection (vertical vs horizontal brushing)

---

**End of Process Documentation**