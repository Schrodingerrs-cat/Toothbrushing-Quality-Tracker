# Multimodal Toothbrushing Data Collection

Synchronized capture of **video, audio, IMU, and hand-pose angles**
during a guided brushing session. Designed for non-technical operators —
single launch, brief consent, live device check, **quadrant-tagged**
collection, and a self-contained per-session output folder.

```
data_collection/
├── run.py                  # entry point
├── config.py               # camera / audio / IMU / protocol settings, QUADRANTS
├── acquisition/
│   ├── video.py            # USB camera → mp4 + frames.csv (+ optional eye blur)
│   ├── audio.py            # USB mic → wav + audio.csv
│   ├── imu.py              # MetaMotion S (BLE) → imu.csv (+ roll/pitch/yaw)
│   └── angles.py           # pi_deploy hand pipeline → angles.csv (+ overlay feed)
├── storage/
│   └── session.py          # per-session folder + metadata.json + segments.csv
├── ui/
│   ├── main_window.py      # QStackedWidget shell, owns recorders
│   ├── consent_dialog.py   # brief click-through attestation + participant ID
│   ├── device_check.py     # live mic / IMU / camera-overlay verification
│   ├── labeled_session.py  # quadrant-driven recording + prompts
│   └── widgets.py          # video preview w/ overlay, meters, big prompt, tile
└── utils/clock.py          # unified Unix-epoch timestamps
```

## Flow

1. **Consent** — one-line attestation + participant ID.
2. **Device check** — live audio meter (tap mic), live accel + gyro plot
   (wiggle the brush), and live camera preview with the **ONNX hand
   skeleton overlaid** so the participant can see the model is tracking.
   Each check auto-passes once it sees signal; Continue lights up when
   camera + mic are good. IMU is recommended but not required.
3. **Labeled collection** — four large quadrant tiles (Upper L/R, Lower
   L/R). Tap a tile → 3-2-1 countdown → big flashing "BRUSH UPPER LEFT"
   prompt + 10 s window → returns to the tile grid with a green ✓ on
   that quadrant. Repeat in any order. All four modalities record
   continuously; each tagged window is written to `segments.csv` with
   the canonical quadrant key as the label.

## Quick start

```bash
cd data_collection
pip install -r requirements.txt
python run.py
```

### Output layout

Each session writes to `sessions/<participant_id>_<timestamp>/`:

```
session_P01_20260418_143012/
├── video.mp4         # H.264-ish, configured fps
├── frames.csv        # frame_index, t_unix
├── audio.wav         # 16 kHz mono by default
├── audio.csv         # block_index, t_unix, samples
├── imu.csv           # t_unix, epoch_ms, ax, ay, az, gx, gy, gz,
│                     #   roll_deg, pitch_deg, yaw_deg, sensor
├── angles.csv        # t_unix, frame_index, wrist_pitch_deg,
│                     #   wrist_roll_deg, brush_yaw_deg, valid
├── keypoints.csv     # (optional) t_unix, frame_index, x0..z20
├── segments.csv      # t_unix_start, t_unix_end, label
│                     #   label ∈ {upper_left, upper_right,
│                     #            lower_left, lower_right}
└── metadata.json     # participant, devices, config, durations
```

All timestamps are **`time.time()` seconds (Unix epoch, UTC)** so any
two streams can be aligned by sorting on `t_unix`.

`segments.csv` is the **labeled-data ground truth**: each row is one
brushing window the participant explicitly attributed to a quadrant by
tapping a tile. Continuous recording is also retained so post-hoc
relabeling stays possible.

## Hardware

| Stream  | Device                       | Driver                      |
|---------|------------------------------|-----------------------------|
| Video   | USB UVC camera               | OpenCV (`cv2.VideoCapture`) |
| Audio   | USB microphone               | `sounddevice` (PortAudio)   |
| IMU     | **MbientLab MetaMotion S**   | `metawear` Python SDK / BLE |
| Angles  | (uses video stream)          | ONNX hand-pose, pi_deploy   |

The hand-pose pipeline reuses the palm + landmark ONNX models already
under `pi_deploy/model/`. No model files are duplicated.

**We do not run toothbrush CNN detection here.** Data collection is
ground-truth capture, not live inference. All three angles in
`angles.csv` are derived purely from the 21 hand landmarks:

* `wrist_pitch_deg` — angle of `wrist → middle MCP`.
* `wrist_roll_deg`  — angle of `index MCP → pinky MCP`.
* `brush_yaw_deg`   — angle of `index MCP → index tip` (proxy for the
  direction the brush head points, assuming a normal pen-style grip).

## IMU orientation

`imu.csv` adds three derived columns alongside the raw 6-axis values:

* `roll_deg`, `pitch_deg` — from gravity each accelerometer sample.
  Stable, no drift, but useless when the brush is in free-fall.
* `yaw_deg` — integrated gyro_z, **drifts**. Reset to 0 at session
  start; treat as a coarse heading hint, not absolute orientation.

The raw `ax/ay/az/gx/gy/gz` columns are the source of truth — re-derive
orientation in post with whatever filter you prefer (Madgwick,
Mahony, complementary, EKF…) if you need accuracy.

## Synchronization

* Each modality runs in its own thread.
* Every sample is stamped with `time.time()` *at write time* on the host.
* Different sample rates (video 30 Hz, IMU 100 Hz, audio continuous,
  angles ≤ video Hz) are kept in their native files; alignment is done
  in post-processing by interpolating onto a common time base.
* IMU device-side timestamps are recorded too (`epoch_ms` from the
  sensor) so BLE-jitter can be corrected if needed.

## Privacy

* **Brief consent click-through** before recording.
* **Eye blur** is a per-session toggle: when on, eyes are detected and
  Gaussian-blurred *before* frames are written to disk. There is no raw
  copy.
* `metadata.json` stores only the participant ID supplied by the
  operator. No name, DOB, etc. are captured by the app.

## Customizing

* **Window length / countdown:** edit `ProtocolConfig.seconds_per_region`
  and `countdown_seconds` in `config.py`.
* **All-keypoints export:** flip `AnglesConfig.save_keypoints = True`
  to also dump 21 × (x,y,z) per frame to `keypoints.csv`.
* **Quadrant labels:** the canonical list lives in `config.QUADRANTS`.
  Change the human-readable label freely; if you change a key, update
  any post-processing that filters `segments.csv` by it.
