# Toothbrushing Quality Tracker (Research Repository)

This repository tracks our end-to-end work on toothbrush detection and brushing-quality monitoring for Raspberry Pi deployment.  
It is a research and iteration repo, so multiple versions coexist and each folder captures a different experiment direction.

## What we are trying to build

- Detect a toothbrush reliably in real time from camera input.
- Keep tracking stable between detector runs (to reduce compute cost).
- Map movement to brushing-session logic (timer, mouth quadrants, activity checks).
- Move from laptop-friendly experiments to Pi-friendly runtime (TFLite/ONNX, lower latency, smaller models).
- Evaluate practical brushing support against real constraints: lighting, occlusion, motion blur, and false positives.

## Repository map

- `Version1/` - initial baseline and early Pi deployment experiments.
- `toothbrush_v2/` - modularized pipeline, cleaner training/eval/export flow, and runtime tracker experiments.
- `toothbrush_v3/` - improved training objective and tracking redesign for better precision and stability.
- `v3_pi/` - Pi-targeted lightweight runtime variant (deployment-focused).
- `hand-gesture-recognition-using-onnx/` - parallel hand-landmark based approach integrated for brushing context and quality signals.

## Version history (what each version tries to do)

### Version 1 (baseline)
- Goal: prove that CNN-based toothbrush detection can run on-device and drive session logic.
- Focus: basic detector + first working brushing session flow.
- Limitation: accuracy and speed tradeoffs were fragile on low-power hardware.

### Version 2 (pipeline cleanup + benchmarking)
- Goal: make the project maintainable and measurable.
- Focus:
  - Better project structure (preprocessing, training, export, benchmark, tracking, session).
  - MobileNet-based detector variants for faster inference.
  - Multi-strategy tracking experiments (CNN + ORB/template/frame-diff combinations).
- Limitation: tracker drift and high false positives in difficult scenes remained a major issue.

### Version 3 (precision + stability push)
- Goal: reduce false positives and improve runtime robustness.
- Focus:
  - Training upgrades (for example focal-style confidence handling and stronger box regression).
  - Smaller input/model choices for faster inference.
  - Tracking redesign (optical-flow-centric + drift checks + state logic).
- Result: better precision/stability than v2, but still sensitive to real-world camera variation and edge cases.

### v3_pi (deployment-first)
- Goal: keep acceptable quality while simplifying runtime for Raspberry Pi.
- Focus: lean pipeline, smaller model footprint, practical controls for headless/display operation.
- Limitation: deployment constraints still require careful threshold tuning and environment-specific calibration.

### Hand-gesture integration (current)
- Goal: combine CNN toothbrush detection with ONNX hand landmark tracking for accurate brush orientation and brushing zone classification.
- Focus:
  - **Brush gate state machine**: CNN scans continuously until toothbrush confirmed in hand (bbox overlaps detected hand), then switches to landmark-driven tracking with periodic CNN re-verification.
  - **Grip detection**: finger-curl + spread heuristic classifies whether the hand is gripping an object (toothbrush) vs open palm.
  - **Hand orientation → tooth zone**: tilt/swing/roll angles from 21-point landmarks map to 6 canonical tooth zones (upper/lower × front/left/right).
  - **ADA brushing quality monitor**: 2-minute timer, per-zone dwell tracking, motion classification, fault alerts.
- Limitation: full hand-gesture pipeline is **too heavy for RPi Zero 2W** (~1-2 FPS). Best used on laptop/desktop for development and quality assessment. Pi deployment should use v3_pi (CNN-only).

## Key issues faced across versions

- **False positives** from background textures, fast lighting changes, or hand-object confusion.
- **Tracker drift** when classical tracking locks on nearby non-toothbrush features.
- **Domain shift** between curated training data and real deployment scenes.
- **Latency vs accuracy** tradeoff on Pi-class devices.
- **Session logic reliability** when detections are intermittent (misses can break smooth quadrant timing).

## Hand-gesture work and credits

The `hand-gesture-recognition-using-onnx/` module extends this project with ONNX hand landmark + gesture signals that support toothbrush position estimation and brushing-quality analysis.

This work is based on and inspired by:

- [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) by [@Kazuhito00](https://github.com/Kazuhito00)

Additional references used in that module are documented in its local README.

## Where to start

- For the latest research pipeline: `toothbrush_v3/README.md`
- For Pi deployment-focused runtime: `v3_pi/README.md`
- For hand-gesture + CNN integration (laptop): `hand-gesture-recognition-using-onnx/README_en.md`

## Platform notes

| Approach | Target hardware | Expected FPS |
|----------|----------------|-------------|
| v3_pi (CNN-only + Kalman) | RPi Zero 2W | 8-12 FPS |
| toothbrush_v3 (CNN + optical flow) | RPi Zero 2W / laptop | 12-15 FPS |
| hand-gesture + CNN integration | Laptop / desktop | 15-30 FPS |
| hand-gesture + CNN integration | RPi Zero 2W | 1-2 FPS (not viable) |

The full hand-gesture pipeline (palm detection + hand landmarks + toothbrush CNN) requires too much compute for the Pi Zero 2W. Use v3_pi for Pi deployment.
