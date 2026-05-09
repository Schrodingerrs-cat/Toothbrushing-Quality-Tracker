# Architecture

This doc covers three contexts. The *models* are the same in all three; only *where they run* changes.

| Context | Hardware | When |
|---|---|---|
| **Training** | Single laptop with GPU, reading recorded sessions from disk | Now → until the model converges |
| **Deployment Case A — offloaded** | Pi Zero 2W (or any small Pi) + central PC on the same LAN | Inference, optimizing for cheap edge hardware |
| **Deployment Case B — on-device** | Upgraded Pi (Pi 4 or Pi 5, 2–4 GB RAM) running everything locally | Inference, optimizing for zero network dependency |

The data-collection pipeline (`data_collection/`) is unaffected by either deployment case — it always records everything to local CSVs on a single laptop for training.

---

## 1. Pipeline overview (same in all three contexts)

```
                    ┌──────────────────────────────────────────────┐
STAGE 1             │                                              │
brushing-gate       │   audio  ─────► [audio CNN]  ──┐             │
                    │   frame  ─────► [brush CNN]  ──┴─► gate ─────┼──► is_brushing ?
                    │                                              │
                    └──────────────────────────────────────────────┘
                                                                    │
                                                  if False ──── skip Stage 2
                                                                    │
                                                  if True
                                                                    ▼
                    ┌──────────────────────────────────────────────────┐
STAGE 2             │                                                  │
quadrant            │  21-pt landmarks (~30 Hz) ─► [landmark encoder] ─┐│
classifier          │                                                  ││
                    │                                                  │└─► [fusion] ─► [classifier head] ─► quadrant ∈ {UL, UR, LL, LR}
                    │                                                  │
                    │  IMU 6-axis (~100 Hz)     ─► [IMU encoder]      ─┘
                    │                                                   │
                    └───────────────────────────────────────────────────┘
```

Five components: two in Stage 1 (audio CNN, brush CNN), three in Stage 2 (landmark encoder, IMU encoder, fusion + classifier). Each is a separate, individually-trainable network.

---

## 2. Per-modality network designs

These are the *trained models*. Their architecture and parameter counts don't depend on deployment case — both Case A and Case B run the same trained weights.

### 2.1 Audio classifier (Stage 1)

**Task:** binary — "brushing sound present in last ~1 second" yes/no.

**Why audio:** brushing has a distinctive acoustic signature (bristles on enamel) that works when the camera can't see the hand at all — exactly the normal state during brushing.

**Input:** log-mel spectrogram, 64 mel bins, 1 s window, 25 ms hop. Standard audio-event-detection front-end. **[EMPIRICALLY SHOWN]** — used by YAMNet, PANNs, AST.

**Architecture:** tiny 2D-CNN (4 conv blocks → GAP → FC). ~50 K params. Custom-trained on our own brushing audio (`data_collection/sessions/*/audio.wav`) plus held-out negative recordings (water running, talking, silence).

**Output:** logit per ~1 s window, smoothed with a short majority vote.

**Pi cost (Case B):** ~5 ms per inference on Pi 4. Fine.

### 2.2 Toothbrush detector CNN (Stage 1)

**Status:** **already exists.** `toothbrush_v3/training/model.py`, MobileNetV3-Small @ 160. ONNX/TFLite exports already in `toothbrush_v3/export/`.

**Use:** thresholded confidence ("brush in frame: yes/no"). We don't need the bounding box at this stage.

**Where it runs:** **on edge in both Case A and Case B.** In both cases its primary job is the same: gate the *landmark model* so we don't run it 30 fps when no brush is visible. (Same pattern as the existing `pi_deploy/` brush-gate state machine.)

### 2.3 Landmark encoder (Stage 2)

**Input:** 21 × (x, y) per camera frame, normalized: wrist `lm[0]` translated to origin, scaled by palm length `‖lm[9] − lm[0]‖`. The upstream ONNX hand-landmark model returns 2D pixel coordinates only — there's no z dimension to use.

**Recommended start:** single-frame MLP, `Linear(42→128)→ReLU→Linear(128→64)→ReLU` → 64-d feature. ~12 K params.

**If single-frame underperforms:** short-stack 1D-CNN over last 5 frames, or 3-block TCN over last 15 frames (~30–80 K params).

**Why per-frame as default:** quadrant is fundamentally a *pose* question and the existing `pi_deploy` zone classifier already works per-frame with downstream majority voting. **[REASONABLE HYPOTHESIS]** — supported by current production code, not yet by an ablation on our own data.

### 2.4 IMU encoder (Stage 2)

**Input:** sliding window of recent IMU samples, *T* = 1.0 s × 100 Hz = ~100 samples × 6 channels (acc + gyro). Optionally append 4 quaternion channels from an offline Madgwick filter (10 channels total). Per-channel z-score standardization over the training set.

**Recommended start:** 1D-CNN, 3 conv blocks (kernel 5, stride 2) → GAP → 64-d feature. ~50 K params.

**Reference:** Hammerla, Halloran & Plötz (IJCAI 2016) — systematic comparison showed well-tuned 1D-CNNs match or beat LSTM/recurrent variants for HAR with IMU. **[EMPIRICALLY SHOWN]**

**Window length *T*:** 1.0 s is the safe HAR default (literature 0.5–2.0 s). Ablate.

**Escalation path if 1D-CNN plateaus:** ConvLSTM (Ordóñez & Roggen, *Sensors* 2016 — `DeepConvLSTM`, the classic HAR baseline). Skip Transformer until both cheaper options are exhausted.

### 2.5 Asynchrony handling — the decision-tick approach

Landmarks arrive at ~30 Hz; IMU at ~100 Hz. **We do not resample either stream.**

**Decision tick = each new landmark frame** (~30 Hz). On every tick:
- Take the just-arrived landmark frame → landmark encoder → 64-d feature.
- Take the most recent IMU window of length *T* → IMU encoder → 64-d feature.
- Both encoders produce fixed-size embeddings.

The asynchrony is **invisible to the network** — each tick the network sees one landmark feature vector and one IMU feature vector, both fixed dim. The IMU encoder gets dense temporal information natively; the landmark encoder gets accurate per-frame anchors. No information destroyed.

**This is not VIO.** VIO estimates continuous 6-DOF pose by integrating IMU forward and correcting with vision — a navigation problem. We do 4-class softmax — a classification problem. Same asynchronous-multimodal *substrate*, different *task*. The decision-tick approach borrows VIO's framing (visual = sparse anchor, inertial = dense between-anchor) without inheriting its filter machinery.

### 2.6 Fusion module (Stage 2)

Five options, with pros/cons. Recommendation depends on deployment case (see §3 and §4).

| # | Strategy | How | Pros | Cons | When |
|---|---|---|---|---|---|
| 1 | **Late concat** | `concat(lm_feat, imu_feat) → MLP → softmax` | Modular, cheap, standard HAR baseline | Doesn't learn per-sample modality weighting | **Always start here** |
| 2 | **Late gated** | #1 + small gate `σ(W·[lm, imu])` learns per-sample mixing | Trusts each modality where reliable; almost free | Slightly harder to train on small data | **Move here once #1 plateaus** |
| 3 | **Cross-attention** | `lm` queries `imu` and vice-versa before classification | Most expressive; cross-modal interactions | Heavier; overfits easily on small data | Viable in Case A; defer in Case B |
| 4 | **Decision-level (ensemble)** | Each encoder has its own classifier; final = weighted vote | Maximum modularity; one bad encoder doesn't tank everything | Loses joint information; usually < feature fusion | Not recommended as primary, useful sanity check |
| 5 | **Async anchor-correction** | IMU runs continuously with hidden state; landmarks "reset" the state when they arrive | Closest to the visual-inertial intuition | No clear HAR precedent, hard to train | **[OPEN QUESTION]** — research direction, bad starting point |

**Refs:** Wang et al. *Pattern Recognition Letters* 2019 (survey); Münzner et al. ACM ISWC 2017 (empirical fusion comparison); Feichtenhofer et al. IEEE CVPR 2016 (gated two-stream).

### 2.7 Classifier head

`Linear(fusion_dim → 64) → ReLU → Linear(64 → 4) → softmax`. Cross-entropy loss. Class weights if data is imbalanced.

For temporal smoothing at inference: per-frame argmax + 15-frame majority vote, *outside* the model so it's swappable. (Same pattern as `pi_deploy`'s zone classifier.)

### 2.8 Total parameter budget

Sized for Case B (Pi 4/5, 2–4 GB RAM) — Case A inherits this as a floor and can scale up.

| Component | Params (rough) |
|---|---|
| Audio CNN | ~50 K |
| Brush CNN (existing MobileNetV3-Small) | ~1.5 M |
| Landmark encoder | ~16 K |
| IMU encoder | ~50 K |
| Fusion + classifier | ~10 K |
| **Total Stage 2 add-on** | **~76 K** |
| **Total pipeline** | **~1.6 M** |

Easily fits Pi 4 (4 GB) at fp32. Pi Zero 2W (Case A edge) only needs the brush + landmark ONNX, which it already runs.

---

## 3. Deployment Case A — Offloaded (Pi + central PC over LAN)

**Motivation:** edge hardware stays cheap (existing Pi Zero 2W); model iteration/retraining is fast (touch only the central server).

```
  EDGE (Pi Zero 2W)                              CENTRAL (LAN PC)
  ─────────────────                              ────────────────

  camera frames ──┐                              ┌─────────────────────────────┐
       (stay      │                              │                             │
       local)     ▼                              │  audio CNN (Stage 1)        │
            [brush CNN] ─────► brush_visible ────┼──┐                          │
                  │            confidence        │  │                          │
                  │                              │  ▼                          │
                  │ if brush                     │  Stage 1 gate ──► is_brush  │
                  │ visible                      │                             │
                  ▼                              │  if is_brush:               │
            [palm + landmark ONNX]               │     ┌──────────────────────┐│
                  │                              │     │ landmark encoder     ││
                  │                              │     │ IMU encoder          ││
                  ▼                              │     │ fusion + classifier  ││
            21x2 landmarks ───────────────────────────►│                      ││
                                                 │     └──────────────────────┘│
  IMU 6-axis (100 Hz, raw) ───────────────────────────► quadrant prediction    │
                                                 │                             │
  audio (Opus-encoded mono 16 kHz) ──────────────►                             │
                                                 └─────────────────────────────┘
```

### Bandwidth (LAN, ~6 MB/s available)

| Stream | Rate |
|---|---|
| Landmarks: 21 × 3 floats + brush_conf + t_unix ≈ 80 B × 30 Hz | 2.4 KB/s |
| IMU: 12 floats × 100 Hz × 4 B | 5 KB/s |
| Audio: Opus mono 16 kHz | 2–4 KB/s |
| **Total** | **~10 KB/s** |

600× headroom on LAN. No need to gate streaming.

### Edge components

- **Brush CNN** — already in `pi_deploy/`. Gates the landmark ONNX so we don't pay 30 fps of landmark inference when no brush is visible. Forwards `brush_visible_confidence` as metadata on each landmark packet.
- **Landmark ONNX** — already in `pi_deploy/model/`. Outputs 21×3 per frame.
- **IMU forwarder** — receives MetaMotion BLE packets, restamps with host `t_unix`, forwards. Same code as `data_collection/acquisition/imu.py` minus the CSV write.
- **Audio capture + Opus encoder** — continuous capture, encode, stream.
- **Local ring buffer (~30 s)** — survives transient WiFi drops. On reconnect, replay backed-up packets with original `t_unix`. Central de-duplicates.

### Central components

- **Audio CNN** (Stage 1).
- **Stage 1 gate logic** — combines incoming `brush_visible_confidence` (from edge metadata) + `audio_brushing_confidence` (computed locally). Strict AND for v1; consider learned gate later.
- **Stage 2 fusion + classifier** — landmark encoder, IMU encoder, fusion, classifier head. Decision tick fires on each landmark packet's `t_unix`.

### Latency budget

| Hop | Estimated |
|---|---|
| Edge: brush CNN + landmark ONNX | ~30 ms |
| Edge → central network (LAN WiFi) | 5–20 ms |
| Central: Stage 1 + Stage 2 inference | <50 ms (modern CPU) |
| Central → edge response (if displayed) | 5–20 ms |
| **Total round-trip** | **~100–120 ms** |

Below the 300 ms "feels real-time" threshold. If latency turns out to be a problem in practice, falling back to Case B is the answer.

### Protocol notes

- Single WebSocket from edge → central, binary length-prefixed frames.
- Each frame: `{stream_id, t_unix, payload}`.
- Edge stamps `t_unix` at *capture time*, not send time. Central buffers per-stream and processes when all three streams have data up to time *t*.
- Ring buffer survives drops; replay on reconnect; central de-dupes by `t_unix`.

### Privacy posture

- Camera frames never leave edge.
- Audio leaves edge but stays on LAN. Same trust boundary as the local PC.
- 21-point landmarks are dramatically less identifying than face video.
- For deployment outside a controlled lab: re-evaluate (Case B is the right answer if audio leaving the device is unacceptable).

### Pros / cons summary

| Pros | Cons |
|---|---|
| Cheap edge hardware (Pi Zero 2W is fine) | Requires LAN to function |
| Easy to retrain/iterate (touch only central) | Audio leaves the device |
| Easy to debug (central sees everything) | Synchronization across three clocks (manageable but real) |
| Central can scale up to bigger models | Operational complexity (two machines instead of one) |

---

## 4. Deployment Case B — On-device (upgraded Pi 4 or Pi 5, 2–4 GB RAM)

**Motivation:** zero network dependency, zero data leaves the device, lowest latency, simplest deployment.

```
  PI 4 / PI 5 (2–4 GB RAM)
  ────────────────────────

  camera ──► brush CNN ──► (gate) ──► palm + landmark ONNX ──┐
                │                                            │
                ▼                                            ▼
         brush_visible ────────────► Stage 1 gate    landmark encoder
                                              ▲              │
  audio ──► audio CNN ─────────────────────────             │
                                              │              │
                                              ▼              ▼
                                        is_brushing?    [fusion + classifier]
                                                              ▲
                                              if True ────────┘
                                                              │
                                                              ▼
                                                         quadrant
  IMU 6-axis (100 Hz) ────────────────────────────────► IMU encoder ─┘
```

### Hardware requirement

- **Pi 4 (4 GB) or Pi 5** is the floor. Pi 5 strongly preferred — Cortex-A76 is ~2.5× faster than Pi 4's A72 for the same model, with NEON SIMD that ONNX Runtime exploits well.
- 2 GB RAM is the absolute minimum (full pipeline including ONNX runtime fits in ~600 MB working set; OS + buffers eat the rest).
- Active cooling recommended for the Pi 5 — the SoC throttles aggressively under sustained inference load.

### Latency budget

All-local, no network:

| Stage | Pi 4 | Pi 5 |
|---|---|---|
| Brush CNN inference | ~30 ms | ~12 ms |
| Audio CNN inference (1 Hz tick, async) | ~10 ms | ~4 ms |
| Palm + landmark ONNX | ~60 ms | ~25 ms |
| IMU encoder (1 s window) | ~5 ms | ~2 ms |
| Landmark encoder | <1 ms | <1 ms |
| Fusion + classifier | <1 ms | <1 ms |
| **Per-frame Stage-2 latency** | **~70 ms** | **~30 ms** |

Pi 5 hits ~30 fps end-to-end. Pi 4 hits ~14 fps end-to-end — not real-time at full camera rate, but plenty for quadrant inference (which only needs to decide once per second or so for a useful UX).

### Quantization

For Pi 4 specifically: int8-quantize all Stage 2 encoders via ONNX Runtime static quantization. Already the export pipeline used in `toothbrush_v3/export/`. Pi 5 might not need it; profile first.

### Pros / cons summary

| Pros | Cons |
|---|---|
| Zero network dependency | Bigger upfront BOM cost (~$80 for Pi 5 vs ~$15 for Pi Zero 2W) |
| Zero data leaves the device (best privacy) | Model retraining requires re-deploying to every device |
| Lowest latency (no network hop) | Higher edge complexity (everything in one process) |
| Simpler operational model | Bound to Pi 4/5 compute ceiling forever |
| No central infrastructure required | Active cooling for Pi 5 |

---

## 5. Choosing between Case A and Case B

| Question | Case A | Case B |
|---|---|---|
| Is the deployment in a controlled environment with reliable LAN? | ✅ | also ✅ |
| Will users tolerate audio leaving the device? | ✅ | ✅ (doesn't apply) |
| Do you want to iterate on the model frequently? | ✅ — easy | ❌ — every device retrained |
| Is BOM cost a hard constraint (mass deployment)? | ✅ — Pi Zero 2W | ❌ — Pi 5 needed |
| Is "must work without internet/LAN" a requirement? | ❌ | ✅ |
| Is per-device privacy the core sell? | ❌ — audio leaves | ✅ — nothing leaves |
| Is sub-100 ms latency a hard requirement? | maybe — depends on LAN quality | ✅ |
| Can the lab maintain a central server? | required | not needed |

**My recommendation:** start with **Case A** for the research prototype because (a) iteration speed during the model-development phase is the dominant cost, (b) the existing edge hardware works as-is, and (c) you can always migrate to Case B later — the trained model is identical. Move to Case B once the model is frozen and you want to ship to clinical sites that don't want a server.

---

## 6. Training plan (same in both deployment cases)

Training happens once, on a laptop with a GPU, reading recorded sessions from `data_collection/sessions/`. The result is a set of trained model weights that work in either deployment case.

### Phase 1 — per-modality baselines (independent)

Goal: confirm each encoder can solo-classify quadrant above chance (25%), and find each modality's ceiling.

1. **Landmark-only.** Train landmark encoder + classifier head on `keypoints.csv` joined with `segments.csv`. Report per-class precision/recall on a leave-one-participant-out split.
2. **IMU-only.** Same pipeline on `imu.csv`. Run an offline Madgwick filter first to clean orientation; ablate raw vs raw+filtered.
3. **Audio-only (Stage 1).** Train audio CNN as a binary brushing detector on `audio.wav` + `segments.csv` with negative-window mining.
4. **Brush CNN sanity check.** Confirm the existing toothbrush detector still hits its reported confidence on data-collection-session frames.

**Expected ceilings (pre-data — to be confirmed):**
- Landmark-only on quadrant: 70–85% accuracy (leave-one-participant-out)
- IMU-only on quadrant: 40–60%
- Fusion: should beat both, ideally 80–90%

If landmark-only ≈ fusion, the IMU isn't pulling its weight — investigate before adding fusion complexity.

### Phase 2 — fusion training

1. Freeze both Stage-2 encoders. Train Option-#1 fusion head (concat) on combined features.
2. Compare to landmark-only and IMU-only baselines.
3. Unfreeze, fine-tune end-to-end with small LR.
4. If the gap to landmark-only is small, swap concat for gated (Option #2). If still small, try cross-attention (Option #3) — viable in both cases now.

### Phase 3 — Stage 1 + Stage 2 integration

1. Wire Stage 1 gate (audio CNN + brush CNN signal) into the pipeline.
2. Validate on full continuous sessions: does the system correctly fire/un-fire across brushing/non-brushing transitions?
3. Measure end-to-end latency in the chosen deployment case.

### Cross-validation

**Leave-one-participant-out, always.** Otherwise the model learns participant-specific quirks (hand size, grip, wrist anatomy) and held-out test looks great but real deployment fails. **[EMPIRICALLY SHOWN]** — Plötz & Hammerla 2018 explicitly call this out as the most common methodological mistake in HAR.

### Loss / metrics

- **Loss:** cross-entropy with optional class weights.
- **Headline metric:** macro-F1 (treats all 4 quadrants equally).
- **Secondary:** per-class precision/recall, confusion matrix.
- **Real-world metric:** time-coverage accuracy — fraction of brushing time correctly attributed to the right quadrant. This is what the dental-care use case actually cares about.

### Class for "between segments" frames

Three options for the windows where no quadrant is being brushed (countdowns, transitions, fumbling):
- (a) **discard** — clean training data, no signal for "not brushing"
- (b) **5th class `not_brushing`** — model learns to output low-confidence in transitions
- (c) **mask in loss** — keep the frames in the dataset but don't train on them

Recommendation: **(b)**. Most deployment-realistic. The deployed system will see "not brushing" frames constantly; pretending they don't exist at training time is a Phase-3-integration footgun.

---

## 7. Open questions to resolve before training begins

1. **Window length *T* for IMU encoder.** 1.0 s default; ablate {0.5, 1.0, 2.0}.
2. **Single-frame vs short-stack landmark encoder.** Start single-frame; have the data infrastructure ready to swap.
3. **Whether to include offline Madgwick-filtered orientation channels** in the IMU encoder input.
4. **Per-participant fine-tuning at deployment.** Could materially boost accuracy if the deployed device sees one user. Decision deferred until baseline numbers exist.
5. **Reference vs deployed model split for Case A.** Once Case B works, we could deploy a *bigger* model on Case A's central (since central has more compute). Worth measuring at the end whether the bigger model is meaningfully better.

---

## References (peer-reviewed only — no preprints, no vendor blogs)

1. **Ordóñez, F. J., & Roggen, D. (2016).** Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. *Sensors*, 16(1), 115. — `DeepConvLSTM`. Classic HAR + IMU baseline.
2. **Hammerla, N. Y., Halloran, S., & Plötz, T. (2016).** Deep, Convolutional, and Recurrent Models for Human Activity Recognition Using Wearables. *IJCAI 2016*. — Justifies starting with 1D-CNN for the IMU encoder.
3. **Wang, J., Chen, Y., Hao, S., Peng, X., & Hu, L. (2019).** Deep Learning for Sensor-based Activity Recognition: A Survey. *Pattern Recognition Letters*, 119, 3–11. — Late-fusion recommendation.
4. **Münzner, S., Schmidt, P., Reiss, A., et al. (2017).** CNN-based sensor fusion techniques for multimodal human activity recognition. *ISWC 2017* (ACM). — Empirical comparison of early/late/hybrid fusion. Late fusion competitive.
5. **Feichtenhofer, C., Pinz, A., & Zisserman, A. (2016).** Convolutional Two-Stream Network Fusion for Video Action Recognition. *IEEE CVPR 2016*. — Gated two-stream fusion (Option #2).
6. **Plötz, T., & Hammerla, N. Y. (2018).** Deep Learning for Human Activity Recognition: Approaches, Challenges and Opportunities. *KDD 2018 Tutorial / IEEE Pervasive Computing*. — Leave-one-participant-out methodology.
7. **Kong, Q., Cao, Y., Iqbal, T., et al. (2020).** PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. *IEEE/ACM TASLP*, 28, 2880–2894. — Audio-event-detection front-end (log-mel + CNN).
8. **Hershey, S., Chaudhuri, S., Ellis, D. P. W., et al. (2017).** CNN architectures for large-scale audio classification. *ICASSP 2017*. — VGGish/YAMNet methodology.
9. **Mahmud, S., Tonmoy, M. T. H., et al. (2020).** Human Activity Recognition from Wearable Sensor Data Using Self-Attention. *ECAI 2020*. — Reference for the (deferred) Transformer IMU-encoder option.

**Tagging conventions used above:**
- `[EMPIRICALLY SHOWN]` — backed by one of the references above.
- `[REASONABLE HYPOTHESIS]` — defensible based on related work or our own production code, not yet ablated on our data.
- `[OPEN QUESTION]` — research direction; not a recommended starting point.
