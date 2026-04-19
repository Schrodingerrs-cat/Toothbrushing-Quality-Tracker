# Multimodal Toothbrushing Data Collection

Synchronized capture of **video, audio, IMU, and hand-pose angles**
during a guided brushing session. Designed for non-technical operators —
single launch, on-screen device checks, click-through consent, scripted
brushing protocol, and a self-contained per-session output folder.

```
data_collection/
├── run.py                  # entry point
├── config.py               # camera / audio / IMU / protocol settings
├── acquisition/
│   ├── video.py            # USB camera → mp4 + frames.csv (+ optional eye blur)
│   ├── audio.py            # USB mic → wav + audio.csv
│   ├── imu.py              # MetaMotion S (BLE) → imu.csv
│   └── angles.py           # pi_deploy hand pipeline → angles.csv
├── storage/
│   └── session.py          # per-session folder + metadata.json
├── protocol/
│   └── brushing.py         # quadrant-prompt state machine
├── ui/
│   ├── main_window.py      # live previews, controls, prompts
│   ├── consent_dialog.py   # consent + participant info
│   └── widgets.py          # video preview, audio meter, IMU plot
└── utils/clock.py          # unified Unix-epoch timestamps
```

## Quick start

```bash
cd data_collection
pip install -r requirements.txt
python run.py
```

That opens the consent dialog → device-check screen → recording window.

### Output layout

Each session writes to `sessions/<participant_id>_<timestamp>/`:

```
session_P01_20260418_143012/
├── video.mp4         # H.264-ish, configured fps
├── frames.csv        # frame_index, t_unix  (for video↔modality alignment)
├── audio.wav         # 16 kHz mono by default
├── audio.csv         # block_index, t_unix  (one row per audio block)
├── imu.csv           # t_unix, ax, ay, az, gx, gy, gz, sensor
├── angles.csv        # t_unix, frame_index, wrist_pitch_deg, wrist_roll_deg, brush_yaw_deg, valid
├── keypoints.csv     # (optional) t_unix, frame_index, x0,y0,z0,…,x20,y20,z20
├── segments.csv      # t_unix_start, t_unix_end, label  (brushing regions)
└── metadata.json     # participant, devices, config, version, durations
```

All timestamps are **`time.time()` seconds (Unix epoch, UTC)** so any
two streams can be aligned by sorting on `t_unix`.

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
ground-truth capture, not live inference — the brush CNN is irrelevant
at this stage and would just add latency. All three angles in
`angles.csv` are derived purely from the 21 hand landmarks:

* `wrist_pitch_deg` — angle of `wrist → middle MCP`.
* `wrist_roll_deg` — angle of `index MCP → pinky MCP`.
* `brush_yaw_deg` — angle of `index MCP → index tip` (proxy for the
  direction the brush head points, assuming a normal pen-style grip).

## Synchronization

* Each modality runs in its own thread.
* Every sample is stamped with `time.time()` *at write time* on the host.
* Different sample rates (video 30 Hz, IMU 100 Hz, audio continuous,
  angles ≤ video Hz) are kept in their native files; alignment is done
  in post-processing by interpolating onto a common time base.
* IMU device-side timestamps are recorded too (`epoch_ms` from the
  sensor) so BLE-jitter can be corrected if needed.

## Privacy

* **Consent flow is mandatory** — no recording until accepted.
* **Eye blur** is a per-session toggle: when on, eyes are detected and
  Gaussian-blurred *before* frames are written to disk. There is no raw
  copy.
* `metadata.json` stores only the participant ID supplied by the
  operator. No name, DOB, etc. are captured by the app.

## Brushing protocol

Default: 6 regions × 10 s. Edit `config.ProtocolConfig` to change. Each
region transition is logged to `segments.csv` with start/stop wall-clock
times so labels survive any clock-drift correction.

## Extending

* **All-keypoints export:** flip `AnglesConfig.save_keypoints = True`
  to also dump 21 × (x,y,z) per frame to `keypoints.csv`.
* **Multiple IMUs:** `acquisition/imu.py` is single-device for
  simplicity; add a second `ImuRecorder` and tag rows via the `sensor`
  column.
* **Headless capture:** `run.py --no-ui --participant P01 --duration 60`
  skips the UI and runs an automated session (useful for testing).
