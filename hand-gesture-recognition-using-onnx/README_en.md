[[Japanese](./README.md) / English]

---
# Hand Gesture Recognition + Toothbrush Tracking (ONNX)

A real-time hand gesture recognition system built on ONNX models (replacing MediaPipe), extended with **toothbrush position estimation** and **ADA-standard brushing quality monitoring**.

Based on [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe).

## What it does

1. **Hand detection** — Detects hands via palm detection + 21-point landmark extraction (all ONNX).
2. **Gesture classification** — Classifies static hand poses (Open/Close/Pointer) and finger motion (Stop/Clockwise/Counter-Clockwise/Move).
3. **Brush position estimation** — Estimates the toothbrush shaft and head position from knuckle (MCP) landmarks. No separate brush detector needed — the brush axis is assumed parallel to the knuckle line.
4. **Tooth zone classification** — Maps hand orientation (tilt, swing, roll) to the tooth zone being brushed (upper/lower jaw, front/left/right molars, inner/outer surface).
5. **Brushing quality monitor** — Tracks ADA compliance: 2-minute total time, 10 s per zone, preferred motion technique.

---

## Quick Start

### 1. Clone and install

```bash
git clone <this-repo>
cd hand-gesture-recognition-using-onnx
pip install -r requirements.txt
```

**Core dependencies** (runtime only):
- `onnxruntime >= 1.12.0` (or `onnxruntime-gpu` for CUDA)
- `opencv-contrib-python >= 4.6.0.66`
- `numpy`

Optional (for retraining models):
- `tensorflow >= 2.10.0`, `torch >= 1.12.0`, `tf2onnx >= 1.12.0`
- `scikit-learn >= 0.23.2`, `matplotlib >= 3.3.2`

### 2. Run the demo

```bash
python app.py
```

This opens two windows:
- **Hand Gesture Recognition** — live webcam feed with landmark skeleton, brush overlay, zone/motion labels, and HUD.
- **Brushing Dashboard** — per-zone progress bars, motion breakdown, ADA pass/fail badges.

### 3. Command-line options

| Flag | Description | Default |
|------|-------------|---------|
| `-d`, `--device` | Camera device number | `0` |
| `-im`, `--image` | Path to an image file (instead of webcam) | `` |
| `-wi`, `--width` | Camera capture width | `640` |
| `-he`, `--height` | Camera capture height | `480` |
| `-mdc`, `--min_detection_confidence` | Palm detection confidence threshold | `0.6` |
| `-dif`, `--disable_image_flip` | Disable horizontal flip of input | off |

Example — run on a video file at lower resolution:
```bash
python app.py --image path/to/video.mp4 --width 320 --height 240
```

### 4. Keyboard controls

| Key | Action |
|-----|--------|
| `ESC` | End session, show report, and quit |
| `k` | Enter keypoint logging mode |
| `h` | Enter point history logging mode |
| `0`-`9` | Set class ID for data logging |
| `a` | Toggle auto-logging |
| `n` | Return to normal mode |

### 5. Session output

- **`output.mp4`** — recorded session video
- **`logs/`** — JSON session reports, fault logs, and `last_report.png` summary card

---

## Brush Position Estimation

The brush position is estimated directly from the hand's **knuckle landmarks** (MCP joints) without any separate brush detector.

### How it works

The toothbrush is held in a closed fist. In this grip:

- The **brush shaft runs parallel to the knuckle line** — the line connecting Index MCP (landmark 5) through Middle MCP (9), Ring MCP (13), to Pinky MCP (17).
- The **brush head extends beyond the index-finger side** of the hand.
- The **brush handle extends beyond the pinky side**.
- The **wrist vector** (wrist → middle MCP) provides an offset so the brush isn't drawn directly on the knuckle line but slightly outward toward the fingertips.

### Landmarks used

```
        Brush HEAD end                    Brush HANDLE end
            |                                  |
            v                                  v
  [5 Index MCP] --- [9 Middle MCP] --- [13 Ring MCP] --- [17 Pinky MCP]
                                                              |
                                                   [0 Wrist] (anchor)
```

### Visualization

The overlay draws:
- **Teal dots** on the four MCP knuckle joints (reference points)
- **Purple line** for the estimated brush shaft (handle → head)
- **Pink rectangle** at the head end representing the bristle area
- **Angle label** showing brush orientation in degrees

### Tuning parameters

`BrushPositionEstimator` accepts these constructor arguments:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `head_extend` | `0.6` | How far the brush head extends past index MCP (as a fraction of knuckle-line length) |
| `handle_extend` | `0.3` | How far the handle extends past pinky MCP |
| `palm_offset` | `0.15` | Shift the brush away from the palm (toward fingertips) |
| `smooth_frames` | `5` | Number of frames for endpoint smoothing |

### Tight coupling to tooth zone

The same knuckle landmarks that define the brush position also drive the zone classifier:

- **Tilt** (wrist vector vertical component) → upper vs lower jaw
- **Swing** (wrist vector horizontal component) → left molars / front / right molars
- **Roll** (palm normal via cross product of wrist vector and pinky vector) → outer vs inner tooth surface

This means the brush position overlay and the zone classification are always geometrically consistent — they share the same landmark-derived coordinate frame.

---

## Tooth Zone Classification

Hand orientation maps to 6 canonical zones:

| Angle | Threshold | Zone |
|-------|-----------|------|
| Tilt > 10 deg | Upper jaw | `upper` |
| Tilt < -10 deg | Lower jaw | `lower` |
| Swing < -25 deg | Left molars | `left_molars` |
| Swing > 25 deg | Right molars | `right_molars` |
| \|Swing\| <= 25 deg | Front teeth | `front` |
| \|Roll\| < 45 deg or > 135 deg | Cheek side | `outer` |
| 45 deg <= \|Roll\| <= 135 deg | Tongue side | `inner` |

---

## Motion Classification

A sliding-window classifier over angle history detects brushing motion:

| Motion | Detection |
|--------|-----------|
| `stationary` | Tilt and swing amplitude < 5 deg |
| `horizontal_scrub` | Swing amplitude >> tilt amplitude |
| `vertical_stroke` | Tilt amplitude >> swing amplitude |
| `circular` | Both axes active with phase offset |
| `mixed` | Significant motion, no clear pattern |

ADA guidance: circular and vertical strokes are preferred over horizontal scrubbing.

---

## Directory Structure

```
.
|-- app.py                              # Main entry point
|-- requirements.txt
|-- README.md / README_en.md
|-- keypoint_classification.ipynb       # Retrain keypoint classifier
|-- point_history_classification.ipynb  # Retrain point history classifier
|-- output.mp4                          # Recorded session video
|-- logs/                               # Session reports and fault logs
|
|-- model/
|   |-- __init__.py
|   |-- palm_detection/                 # Stage 1: palm bounding box
|   |-- hand_landmark/                  # Stage 2: 21-point landmarks
|   |-- keypoint_classifier/            # Static hand pose (Open/Close/Pointer)
|   +-- point_history_classifier/       # Finger motion (Stop/CW/CCW/Move)
|
+-- utils/
    |-- __init__.py
    |-- utils.py                        # Image crop/rotate/pad helpers
    |-- cvfpscalc.py                    # FPS calculator
    |-- math_utils.py                   # as_xyz, normalize_vec, cross3
    |-- toothbrush_tracking.py          # Angles, zones, motion, BrushPositionEstimator
    |-- brushing_session.py             # ADA quality monitor + HUDState
    +-- hud.py                          # OpenCV drawing (HUD, dashboard, report)
```

---

## Training (Gesture Classifiers)

### Hand Sign Recognition
1. Press `k` to enter keypoint logging mode.
2. Press `0`-`9` to assign a class ID while showing the gesture.
3. Data is appended to `model/keypoint_classifier/keypoint.csv`.
4. Open `keypoint_classification.ipynb` and run all cells.
5. Update `keypoint_classifier_label.csv` if you changed the number of classes.

### Finger Gesture Recognition
1. Press `h` to enter point history logging mode.
2. Press `0`-`9` while performing the gesture.
3. Data is appended to `model/point_history_classifier/point_history.csv`.
4. Open `point_history_classification.ipynb` and run all cells.
5. Update `point_history_classifier_label.csv` if you changed the number of classes.

---

## References
- [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe)
- [geaxgx/depthai_hand_tracker](https://github.com/geaxgx/depthai_hand_tracker)
- [PINTO0309/simple-onnx-processing-tools](https://github.com/PINTO0309/simple-onnx-processing-tools)

## License
Apache-2.0 — see [LICENSE](LICENSE).
