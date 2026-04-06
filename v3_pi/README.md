# v3 Pi — Toothbrush Tracker for Raspberry Pi Zero 2W

CNN-only toothbrush detection. No classical tracker — runs MobileNetV3-Small (160x160, 3.9MB TFLite) every frame with Kalman smoothing.

## Setup

```bash
cd v3_pi
pip install -r requirements.txt
```

If `tflite-runtime` fails, try:
```bash
pip install ai-edge-litert
```

## Run

```bash
# With HDMI display
python3 run.py --display

# Headless (SSH)
python3 run.py --headless

# Custom threshold
python3 run.py --display --conf_threshold 0.5
```

## Controls

- `SPACE` — start/stop brushing session
- `r` — reset pipeline
- `q` — quit

## Files

```
v3_pi/
├── models/
│   └── detector_v3_lowlight_160_float32.tflite  (3.9MB)
├── tracking/
│   ├── detector.py         # TFLite CNN inference
│   ├── pipeline.py         # CNN-only pipeline + Kalman
│   ├── kalman_tracker.py   # Bbox smoothing
│   ├── state_machine.py    # SEARCHING/TRACKING states
│   └── frame_diff.py       # Motion fallback
├── session/
│   └── brushing_session.py # Quadrants, timer, motion
├── run.py                  # Entry point
└── requirements.txt
```
