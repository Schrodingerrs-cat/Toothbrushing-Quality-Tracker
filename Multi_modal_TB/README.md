# Multi-modal Toothbrushing Pipeline

Design workspace for the multi-modal brushing-monitoring system. This folder holds **planning artifacts only** — no code yet. Once we converge on an architecture, training/inference code will land in submodules under this folder.

## Goal

Build a two-stage brushing-monitoring pipeline. The *trained models* are the same in all contexts; **deployment topology** is the variable:

1. **Stage 1 — Brushing-activity gate.** Determine *whether* brushing is happening at all. Inputs: audio + RGB frame. Output: binary `is_brushing`. Heavy stages (Stage 2) only fire when this is `True`.
2. **Stage 2 — Quadrant classifier.** Given that brushing is happening, determine *which* of four mouth quadrants is currently being brushed. Inputs: 21-point hand landmarks (asynchronous, ~30 Hz) + IMU 6-axis (~100 Hz). Output: 4-class softmax over `{upper,lower}_{left,right}`.

The two stages are deliberately decoupled: they solve different problems with different signals, and conflating them is what derailed earlier brainstorming sessions.

## Folder layout (planned)

```
Multi_modal_TB/
├── README.md            # this file
├── architecture.md      # per-network designs, fusion strategies, training plan, references
└── (later: per-modality training/export subfolders)
```

## Status of components

| Component | Status | Source |
|---|---|---|
| Hand-landmark extractor (palm + 21-pt ONNX) | **Available** | `pi_deploy/model/` (used by `data_collection/acquisition/angles.py`) |
| Toothbrush detector CNN | **Available** | `pi_deploy/model/` and `toothbrush_v3/` (training, ONNX/TFLite export) |
| Audio classifier ("brushing sound") | **Not started** | Stage 1 work item |
| Landmark encoder (→ quadrant features) | **Not started** | Stage 2 work item |
| IMU encoder (→ quadrant features) | **Not started** | Stage 2 work item |
| Fusion + classifier head | **Not started** | Stage 2 work item |
| Training data | **Collection just started** | `data_collection/sessions/` (real sessions begin after the recent visual-inertial readiness fixes) |

## Deployment topology

Two cases for inference deployment, both covered in `architecture.md`:

| Case | Hardware | Where the network runs |
|---|---|---|
| **A — Offloaded** | Pi Zero 2W on edge + central PC on LAN | Edge runs only brush CNN + landmark ONNX; everything else (audio CNN + Stage 2 fusion) runs on central |
| **B — On-device** | Upgraded Pi 4 or Pi 5 (2–4 GB RAM) | Everything runs locally; no network dependency |

Same trained weights. The split is purely about *where* they execute.

## What this design must respect

These constraints shape everything in `architecture.md`:

- **No downsampling of IMU.** The whole reason we record IMU at 100 Hz is to capture motion the 30 fps camera misses. Downsampling defeats the purpose.
- **No upsampling of landmarks.** Interpolated landmarks add no real information and risk teaching the model spurious patterns.
- **Asynchrony is a feature, not a bug.** Each modality runs at its native rate. The fusion architecture handles mismatched timelines via the decision-tick approach.
- **Visual-inertial framing, not visual-inertial *odometry*.** VIO is a navigation problem (continuous pose). Ours is classification (4 discrete quadrants). The "sparse anchor + dense between-anchor" intuition transfers; the EKF/filter machinery does not.
- **Honest grounding.** Every recommendation is tagged `[EMPIRICALLY SHOWN]`, `[REASONABLE HYPOTHESIS]`, or `[OPEN QUESTION]`. References are peer-reviewed only.
