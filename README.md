# Toothbrushing Quality Tracker (Research Repository)

This repository tracks our end-to-end work on toothbrush detection and brushing-quality monitoring for Raspberry Pi deployment.  
It is a research and iteration repo, so multiple versions coexist and each folder captures a different experiment direction.

## What we are trying to build

- Detect a toothbrush reliably in real time from camera input.
- Keep tracking stable between detector runs (to reduce compute cost).
- Map movement to brushing-session logic (timer, mouth quadrants, activity checks).
- Move from laptop-friendly experiments to Pi-friendly runtime (TFLite/ONNX, lower latency, smaller models).
- **Add IMU + audio as first-class signals** so the system works when the camera can't see the hand (the normal case during brushing) — current direction, see `Multi_modal_TB/`.
- Evaluate practical brushing support against real constraints: lighting, occlusion, motion blur, and false positives.

## Repository map

**Active work (current direction — multimodal):**

- `data_collection/` - **multimodal capture app** (video + audio + IMU + 21-pt landmarks) with consent flow, randomized-tile labeled brushing protocol, and per-session output folders. Source of training data for the multimodal pipeline.
- `Multi_modal_TB/` - **design workspace** for the trained two-stage pipeline (Stage 1 brushing-gate, Stage 2 quadrant classifier). Covers training plus two deployment topologies (offloaded edge+central, on-device upgraded Pi). Planning artifacts only — no code yet.

**Existing pipeline (used by `data_collection/` and `pi_deploy/`):**

- `pi_deploy/` - **integrated Pi runtime** combining the toothbrush CNN, palm + 21-pt landmark ONNX, and brushing-quality monitor. The brush-gate state machine pattern here is the reference for how Stage 1 will gate Stage 2.
- `toothbrush_v3/` - current training / experiment home for the toothbrush detector CNN. ONNX/TFLite export pipeline.
- `hand-gesture-recognition-using-onnx/` - upstream hand-landmark pipeline vendored and reused by `pi_deploy/` and `data_collection/`.

**Historical (kept for reference, not modified):**

- `Version1/` - initial baseline.
- `toothbrush_v2/` - modularized pipeline, tracker experiments.
- `v3_pi/` - earlier Pi-only CNN-only variant (superseded by `pi_deploy/` for integrated runs).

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

### Hand-gesture integration (`pi_deploy/`)
- Goal: combine CNN toothbrush detection with ONNX hand landmark tracking for accurate brush orientation and brushing zone classification.
- Focus:
  - **Brush gate state machine**: CNN scans continuously until toothbrush confirmed in hand (bbox overlaps detected hand), then switches to landmark-driven tracking with periodic CNN re-verification.
  - **Grip detection**: finger-curl + spread heuristic classifies whether the hand is gripping an object (toothbrush) vs open palm.
  - **Hand orientation → tooth zone**: tilt/swing/roll angles from 21-point landmarks map to 4 canonical mouth quadrants via hand-tuned thresholds.
  - **ADA brushing quality monitor**: 2-minute timer, per-zone dwell tracking, motion classification, fault alerts.
- Limitation: zone classifier is heuristic, not learned. Quadrant calls are sensitive to camera angle and assume right-handed users.

### Multimodal pipeline (current — `data_collection/` + `Multi_modal_TB/`)
- Goal: replace the heuristic zone classifier with a *learned* multimodal model. Add IMU + audio so the system works when the camera can't see the hand (the normal state during brushing).
- Approach: two-stage pipeline.
  - **Stage 1 — brushing-activity gate.** Audio CNN + toothbrush CNN → binary `is_brushing`.
  - **Stage 2 — quadrant classifier.** 21-pt hand landmarks (~30 Hz) + IMU 6-axis (~100 Hz) fused via a learned encoder, output a 4-class softmax over `{upper,lower}_{left,right}`.
- Training data: collected via `data_collection/` (multimodal capture with quadrant-tagged brushing windows, randomized tile placement to prevent order-leakage, full 21x3 landmarks saved by default).
- Two deployment topologies under consideration: **offloaded** (Pi Zero 2W edge + central PC over LAN) and **on-device** (upgraded Pi 4/5 with 2–4 GB). Same trained weights, different physical placement. See `Multi_modal_TB/architecture.md` for full design.
- Status: data collection just started; design doc complete; no training code yet.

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

**For active multimodal work:**
- `data_collection/README.md` — multimodal capture protocol + per-session output format
- `Multi_modal_TB/README.md` — design overview for the trained pipeline
- `Multi_modal_TB/architecture.md` — full per-modality network designs, fusion strategies, deployment topologies, training plan, references

**For the existing CNN + landmark pipeline:**
- `pi_deploy/README.md` — integrated runtime (CNN + landmarks + brushing-quality monitor)
- `toothbrush_v3/README.md` — toothbrush detector training / export
- `hand-gesture-recognition-using-onnx/README_en.md` — upstream hand-landmark pipeline

## Platform notes

| Approach | Target hardware | Expected FPS / latency |
|----------|----------------|----------------|
| v3_pi (CNN-only + Kalman) | RPi Zero 2W | 8-12 FPS |
| toothbrush_v3 (CNN + optical flow) | RPi Zero 2W / laptop | 12-15 FPS |
| pi_deploy (CNN + landmarks, brush-gate state machine) | RPi Zero 2W | viable — heavy stages gated |
| Multimodal Case A (Pi Zero 2W + LAN central) | Pi Zero 2W edge + PC | ~100-120 ms round-trip |
| Multimodal Case B (on-device) | RPi 4 (4 GB) / RPi 5 | Pi 4 ~14 FPS, Pi 5 ~30 FPS |

The original full hand-gesture pipeline (palm detection + hand landmarks + toothbrush CNN every frame) was too heavy for the Pi Zero 2W. The brush-gate state machine in `pi_deploy/` is what makes it viable: heavy stages only fire when a brush is in frame.

The multimodal pipeline in `Multi_modal_TB/` extends this further by treating IMU + audio as primary signals (so the system works when the camera can't see the hand) and supporting two deployment topologies — keep the existing edge hardware and offload to a PC, or upgrade the Pi and run everything locally.
