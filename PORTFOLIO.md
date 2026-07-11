# Toothbrushing Quality Tracker — Edge-AI Research Project

A multi-year research and engineering project to build a real-time toothbrushing-quality monitor that runs on a **Raspberry Pi Zero 2W** (512 MB RAM, quad-core Cortex-A53 @ 1 GHz). The system detects a toothbrush in the camera feed, tracks the user's hand, infers which of the four mouth quadrants is being brushed, monitors session duration and motion quality against the ADA 2-minute / 30-s-per-zone guideline, and produces a per-session report.

The repository captures the full lifecycle: data collection → annotation → augmentation → model training → quantization/export → deployment → in-field tuning. Five generations of the system coexist in the repo as semi-independent folders, each one a discrete research direction. The most recent direction is a learned, **multimodal** pipeline (video + audio + IMU + hand landmarks) designed to keep working when the hand occludes the camera — the *normal* state during brushing.

---

## 1. Problem framing

A naive solution — "run a CNN every frame on the Pi" — fails for three reasons:

1. **Compute budget.** Even a 1.5 M-parameter MobileNetV3-Small takes 100–200 ms/frame on a Pi Zero 2W — under 10 FPS *before* anything else runs.
2. **Occlusion.** When the brush is *in the mouth* (the entire interesting interval), the camera mostly sees the back of the user's hand. Vision-only systems silently degrade exactly when they matter most.
3. **False positives.** Backgrounds, hand-edges and similarly-shaped objects fool a single-shot detector; a session monitor that gets random spurious detections is worse than useless.

The whole project is structured around progressively attacking these three constraints.

---

## 2. Architectural evolution

| Version | Direction | Key insight |
|---|---|---|
| **Version 1** | ResNet18 detector + classical CV proof-of-concept | Showed end-to-end CNN-on-Pi was viable, but fragile at low FPS. |
| **Version 2** | Modularized pipeline, MobileNet variants, ORB / template / frame-diff tracker experiments | Tracker drift on background features remained a hard ceiling. |
| **Version 3** (`toothbrush_v3/`) | Focal + CIoU loss, label smoothing, staged fine-tuning, 160×160 grayscale MobileNetV3-Small, Lucas–Kanade optical-flow tracker with forward-backward consistency, Kalman smoothing, EMA-smoothed state machine, adaptive CNN interval | F1: 0.61 → **0.79** (+29 %), precision 0.45 → **0.66** (+47 %), ONNX inference ~**1.6 ms**. |
| **v3_pi** | Pi-only CNN-only deployment (3.9 MB TFLite, Kalman smoothing only) | Clean baseline for headless / CNN-only benchmarking. |
| **pi_deploy** | Integrated runtime: brush CNN + palm detector + 21-pt hand landmarks + brushing-quality monitor, gated by a **brush-state machine** | Makes the full pipeline viable on Pi Zero 2W by ensuring heavy stages fire only when a brush is in frame. |
| **Multi-modal (current)** | Two-stage learned pipeline: **Stage 1** binary brushing-gate (audio CNN + brush CNN), **Stage 2** quadrant classifier (landmark encoder + IMU encoder + fusion + softmax over 4 quadrants) | Treats IMU + audio as first-class signals; same trained weights deploy to either *Pi+server (offloaded)* or *Pi 4/5 (on-device)*. |

---

## 3. The brush-gate state machine (the core insight)

The integrated `pi_deploy` runtime is built around a two-state gate:

- **SCANNING** — only the CNN runs (every frame). Hand pipeline is dormant. ~12–17 FPS.
- **TRACKING** — palm + 21-pt landmark ONNX run; CNN re-verifies every ~90 frames (`--recheck-interval`). After `--recheck-miss-limit` consecutive misses, gate drops back to SCANNING.

This pattern is what makes a "CNN + palm + landmarks every frame" design — which is *infeasible* on a Pi Zero — viable, because the heavy stages amortize over only the active intervals. The same gating pattern is the blueprint for the new multimodal Stage-1 → Stage-2 hand-off.

Per-frame, while TRACKING, the system produces:

- **Zone** — one of 4 canonical quadrants. Derived from **landmark visibility** rather than 3-D pose:
  - *Side:* PIP-span ratio `‖lm[6] − lm[18]‖ / ‖lm[9] − lm[0]‖` (threshold 0.55).
  - *Jaw:* screen-y delta `(lm[18].y − lm[6].y) + (lm[17].y − lm[5].y)` (sign decides upper/lower).
  - Smoothed by a 15-frame majority vote.
- **Motion** — `stationary` / `horizontal_scrub` / `vertical_stroke` / `circular` / `mixed` over a 20-frame window of tilt/swing/roll.
- **Grip** — confidence ∈ [0, 1] from finger-curl geometry; used to suppress zone updates when the hand isn't actually holding a brush.
- **Brush overlay** — PCA fit through PIP joints {6, 10, 14, 18}, laterally offset (the handle is *parallel* to the PIP line, not coincident).
- **Session report** — written to `logs/last_report.{json,png}` on clean exit; per-zone dwell, motion mix, total active time vs the ADA target.

---

## 4. Detector model (toothbrush_v3)

- **Output head:** single-object detector — 5 sigmoid-activated values `[x, y, w, h, confidence]`, all normalized to `[0, 1]`.
- **Backbone:** swappable — `resnet` (ResNet18 @ 416), `mobilenet` (MobileNetV3-Small @ 224 or 160). MobileNet-160 is the Pi deployment choice.
- **Loss:** focal confidence + CIoU bbox, `λ_box=5.0`, `λ_conf=3.0`, `label_smoothing=0.1`. Replaced the v2 BCE + L1 combo that couldn't handle class imbalance.
- **Training schedule:** backbone frozen for `--freeze_epochs` (head-only warm-up), then unfrozen with differential LR (`--backbone_lr 1e-4`). Stops backbone weights from being trampled before the head stabilizes.
- **Data:** YOLO-format annotations; negative samples encoded as point form `0 0.5 0.5 0.0 0.0`. ~1.3 K consolidated unique images (MD5-deduplicated), 5× augmented (HFlip, Rotate ±15°, brightness/contrast, blur, Gaussian noise, JPEG-compression artifacts, MotionBlur, CLAHE, CoarseDropout), 70/15/15 train/val/test split — augmentations grouped by source image to prevent train/val leakage.
- **Export pipeline:** PyTorch → ONNX (opset 11, constant folding) → TFLite (via `onnx2tf`) → optional INT8 static quantization (`quantize_onnx.py` / `quantize_tflite.py`).

### v3 vs v2 (test-set)

| Metric | v2 (224) | v3 (160) | Δ |
|---|---|---|---|
| Accuracy | — | 87.7 % | — |
| Precision | 0.452 | 0.664 | +47 % |
| Recall | 0.953 | 0.975 | +2 % |
| F1 | 0.613 | 0.790 | +29 % |
| Avg IoU | 0.437 | 0.561 | +28 % |
| Inference (ONNX) | ~2.4 ms | **1.6 ms** | −33 % |

### Tracking layer (v3)

`tracking/pipeline.py` orchestrates: (1) CNN detector — periodic or on tracking loss; (2) pluggable backend (`optflow` / `orb` / `mosse` / `kcf` / `none`); (3) SEARCHING / TRACKING state machine with temporal voting and EMA confidence smoothing; (4) Kalman filter for bbox smoothing and short-term prediction during gaps; (5) frame-differencing to recover an ROI hint when both CNN and tracker fail; (6) **adaptive CNN interval** — more stable tracking → less frequent CNN, less stable → more frequent. Brings effective FPS from ~2 (CNN-every-frame) to ~12–15 on Pi.

The **optical-flow tracker** specifically replaced ORB after we discovered ORB was matching *background* features (door frames, face edges) with inflated confidence — i.e. drifting silently while reporting it was fine. The Lucas–Kanade variant uses a forward-backward consistency check; confidence is the *ratio of surviving points*, which is actually meaningful.

---

## 5. Data-collection app (`data_collection/`)

A PyQt5 desktop application built for **non-technical operators** (lab assistants, RAs) to collect multimodal training data for the upcoming learned pipeline. It captures four modalities in parallel threads, synchronizes them by host `time.time()` stamped at write, and writes one self-contained folder per session.

- **Video** (USB UVC, 30 FPS) → `video.mp4` + `frames.csv (frame_index, t_unix)`. Optional eye-blur runs *before* frames hit disk — there is no raw copy.
- **Audio** (USB mic, 16 kHz mono, `sounddevice`) → `audio.wav` + per-block `audio.csv (block_index, t_unix, rms, peak)`.
- **IMU** (**MbientLab MetaMotion S** worn on the brushing wrist, BLE via the `metawear` SDK, 100 Hz 6-axis acc+gyro) → `imu.csv` with both device `epoch_ms` (no BLE jitter) and host `t_unix` (absolute zero anchor). Derived `roll_deg`, `pitch_deg`, `yaw_deg` columns are added but raw 6-axis remain source-of-truth.
- **Hand-pose angles + full landmarks** (reuses the ONNX palm + 21-pt landmark models from `pi_deploy/model/` — *not* the brush CNN; this is ground-truth capture, not live inference) → `angles.csv` (wrist pitch/roll, validity flag) and `keypoints.csv` (21×(x, y) per detected hand per frame).

### Session flow (designed for clean labels)

1. **Consent** — one-line attestation + participant ID.
2. **Device check** — live mic meter, live accel/gyro plot, live camera preview with the **ONNX hand skeleton overlaid** so the participant can visually confirm tracking is working. Each modality auto-passes once it sees signal.
3. **Labeled brushing protocol** — a 2×2 grid of large quadrant tiles (Upper L/R, Lower L/R). Tap a tile → 3-2-1 countdown → 30-s flashing prompt → tile gets a green ✓. **Tile positions are randomized per session** so habit-driven click order can't leak into labels via slowly drifting features. The chosen layout is recorded in `metadata.json:tile_layout` for post-hoc audit.
4. **Negative-activity collection** — auto-advances to a 1×3 grid of *non-brushing* activities (drinking water, washing face, combing hair) with the same protocol. Positions also randomized. These roll up to a `not_brushing` class for the gate but are kept activity-tagged for future HAR work.

`segments.csv` is the labeled-data ground truth (start/end + class per tagged window), written incrementally so a crash mid-session doesn't lose anything. `metadata.json` is written on clean exit and records device IDs, sample counts, BLE-disconnect events, the randomized layouts, and the full segment list.

The crucial design rule: **timestamps everywhere are host `time.time()` Unix epoch UTC**, stamped at write — any two streams can be aligned by sorting on `t_unix`. IMU also carries device-side `epoch_ms` so BLE jitter is *correctable* but never *baked in*.

---

## 6. Multimodal pipeline (current research direction)

Replaces the heuristic zone classifier with a *learned* two-stage model that treats IMU + audio as first-class signals. Design lives in `Multi_modal_TB/architecture.md`; training code intentionally deferred until enough sessions are recorded.

**Stage 1 — brushing-activity gate.** Tiny audio CNN (log-mel spectrogram → 4 conv blocks → GAP → FC, ~50 K params) + existing brush CNN → binary `is_brushing`. Stage 2 only fires when this is True — same gating pattern as `pi_deploy`'s brush-gate state machine.

**Stage 2 — quadrant classifier.** Landmark encoder (single-frame MLP over 21 normalized landmarks, ~16 K params) + IMU encoder (1-D CNN over a 1-s, 100-Hz window of 6-axis acc+gyro, ~50 K params; following Hammerla, Halloran & Plötz IJCAI 2016 showing well-tuned 1-D CNNs match LSTMs for HAR) → fusion → softmax over 4 quadrants. Total Stage-2 add-on: ~76 K params.

### Asynchrony handling — the "decision-tick" approach

Landmarks arrive at ~30 Hz; IMU at ~100 Hz. The pipeline **never resamples either stream**:

- Decision tick = each new landmark frame.
- On each tick: take the just-arrived landmark frame → landmark encoder → 64-d feature; take the most recent IMU window of length *T* → IMU encoder → 64-d feature; fuse.

Asynchrony becomes invisible to the network. The IMU encoder gets dense temporal information natively; the landmark encoder gets accurate per-frame anchors. This is *not* visual-inertial odometry — VIO is continuous pose estimation by integration + EKF correction; this is 4-class softmax. The "sparse anchor + dense between-anchor" framing transfers; the filter machinery does not.

### Two deployment topologies, same trained weights

| Case | Hardware | Where it runs |
|---|---|---|
| **A — Offloaded** | Pi Zero 2W edge + central PC on LAN | Edge: brush CNN + landmark ONNX only. Central: audio CNN + Stage 2 fusion. Estimated **~100–120 ms round-trip**. ~10 KB/s upstream (landmarks + IMU + Opus audio) — 600× LAN headroom. |
| **B — On-device** | Pi 4 (4 GB) or Pi 5 | Everything local. Estimated **~70 ms/frame on Pi 4** (~14 FPS), **~30 ms on Pi 5** (~30 FPS). |

Case A optimizes iteration speed (retrain only the central server); Case B optimizes privacy and zero-network-dependency. The trained weights are identical — only deployment placement differs.

### Methodological discipline

- **Leave-one-participant-out** cross-validation is the only honest evaluation; participant-specific quirks (hand size, grip, wrist anatomy) make naive splits look great and fail in deployment (Plötz & Hammerla 2018).
- "Between-segment" frames are kept as a 5th `not_brushing` class so the model learns the realistic distribution rather than only the clean labeled windows.
- All design claims in the doc are tagged `[EMPIRICALLY SHOWN]`, `[REASONABLE HYPOTHESIS]`, or `[OPEN QUESTION]`. References are peer-reviewed only — no preprints, no vendor blogs.

---

## 7. Engineering trade-offs that drove the architecture

These are the constraint-driven decisions that shaped the system; together they make the difference between "tech demo" and "runs on hardware in front of a real user":

- **CNN-every-frame is dead on a Pi Zero.** Hence the hybrid CNN + classical-CV tracker (v3), then the brush-gate state machine (pi_deploy), then the Stage-1/Stage-2 split (multimodal).
- **Training and inference preprocessing must match.** v3 models train on 3-channel *grayscale*; a colour/gray mismatch silently tanks confidence on the Pi (where the camera input often *is* effectively gray). The `--grayscale` flag is a tripwire as much as a feature.
- **Zone thresholds are hand-tuned for a reason.** The 0.55 PIP-span threshold and the y-delta sign rule for jaw selection were derived from `--debug-zone` traces with a known right-handed user. Re-tune on camera-angle change or handedness change; don't treat as universal.
- **`.pyc` caching bites after `rsync`/`git pull` on the Pi.** A code change can appear inert because an old `__pycache__` is still loaded. Documented in every README as a first-line diagnostic.
- **64-bit Pi OS is non-negotiable.** `onnxruntime` only publishes `aarch64` wheels, not `armhf`. Bookworm + 64-bit Lite is the recommended target (Python 3.11, `libopenblas0`, `libatlas3-base`).
- **Threaded frame grabber, "capture drop = 75 %" is normal.** The camera pulls at 30 fps while the pipeline consumes at inference rate (~5 fps in TRACKING) — dropped frames are stale duplicates by construction, not lost data. Documented so an operator doesn't chase a non-bug.
- **Privacy at the data layer.** Eye-blur runs before frames are persisted (no raw copy); `metadata.json` records *only* the operator-supplied participant ID; landmarks are dramatically less identifying than face video and are what's sent over LAN in Case A.

---

## 8. Tech stack

| Layer | Stack |
|---|---|
| Training | PyTorch + torchvision, Albumentations, ONNX, onnx2tf, ONNX Runtime quantization, TensorBoard |
| Edge runtime | ONNX Runtime (`aarch64`), `tflite-runtime` (alternate `ai-edge-litert`), OpenCV (`opencv-python-headless` on Pi), NumPy |
| Hand pipeline | Vendored palm-detection + 21-pt hand-landmark ONNX models (Kazuhito00 lineage), reused unchanged across `pi_deploy/` and `data_collection/` |
| Data app | PyQt5, `sounddevice` (PortAudio), `metawear` Python SDK over BLE, threaded acquisition with shared Unix-epoch clock |
| Sensors | Raspberry Pi Camera v2 (or USB UVC), USB microphone, MbientLab MetaMotion S IMU (BLE, 100 Hz 6-axis) |
| Deployment | Raspberry Pi Zero 2W (current edge target — 512 MB, quad-core A53); Pi 4 / Pi 5 (proposed for on-device multimodal); HDMI framebuffer (`/dev/fb0`) rendering — no X11 required; optional systemd auto-start |
| Tools | `rsync` workflow for laptop → Pi sync, `--debug-zone` instrumentation, `tools/build_tracking_report.py` for auto-regenerating the math reference doc, ad-hoc benchmark scripts |

---

## 9. Outcomes & scope summary

- **Detector:** F1 0.79, 1.6 ms ONNX inference on laptop, 3.9 MB TFLite on Pi.
- **Integrated runtime:** real-time on a Pi Zero 2W (~12–17 FPS scanning, ~4–8 FPS while tracking with full hand pipeline), HDMI output without a desktop environment, clean Ctrl-C session reports.
- **Data-collection app:** consent-flow gated, multimodal, randomized-layout, crash-survivable session writer ready to feed the next-generation learned pipeline.
- **Multimodal design:** complete two-stage architecture with cited references, parameter budgets per Pi class, bandwidth/latency budgets per deployment topology, and a phased training plan.

**Scope:** ~5 versioned subsystems, ~3 deployment targets (laptop, Pi Zero 2W, proposed Pi 4/5 + central server), 4 modalities (vision, audio, IMU, landmarks), CNN training + classical-CV tracking + state-machine integration + Qt desktop app + edge deployment + multimodal-fusion design — all in one repository, with engineering decisions documented at the level of *why this threshold, on this hardware, against which prior failure*.
