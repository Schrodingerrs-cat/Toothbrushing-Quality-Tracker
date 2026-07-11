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
3. **Labeled brushing collection** — four large quadrant tiles (Upper
   L/R, Lower L/R). Tap a tile → 3-2-1 countdown → big flashing "BRUSH
   UPPER LEFT" prompt + 30 s window → returns to the tile grid with a
   green ✓ on that quadrant. Repeat in any order. All four modalities
   record continuously; each tagged window is written to `segments.csv`
   with the canonical quadrant key as the label.

   **Tile positions are randomized per session.** Each launch shuffles
   the four tiles into the 2×2 grid so habit-driven click order ("I
   always tap top-left first") cannot leak into labels via slowly-
   drifting features. The chosen layout is recorded in
   `metadata.json:tile_layout` for post-hoc audit.

4. **Negative-activity collection (auto-progression).** Once all four
   quadrants are completed, the picker auto-swaps to a 1×3 grid of
   non-brushing activity tiles: **Drinking water, Washing face, Combing
   hair**. Same protocol — tap → countdown → 30 s window → ✓. These
   labels go into the same `segments.csv`. For the brushing-gate task
   they all roll up to `not_brushing`; the activity-specific labels are
   preserved for future human-activity-recognition work. Activity tile
   positions are also randomized per session
   (`metadata.json:activity_layout`). The operator can hit Finish at
   any point to skip the activity phase entirely.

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
├── audio.csv         # block_index, t_unix, samples, rms_norm, peak_norm (sync + per-block level)
├── imu.csv           # t_unix, epoch_ms, ax, ay, az, gx, gy, gz,
│                     #   roll_deg, pitch_deg, yaw_deg, sensor
├── angles.csv        # t_unix, frame_index, hand,
│                     #   wrist_pitch_deg, wrist_roll_deg, valid
├── keypoints.csv     # t_unix, frame_index, hand,
│                     #   x0,y0,z0, …, x20,y20,z20
│                     #   (x,y in source-frame pixels; z is wrist-
│                     #    relative depth in MediaPipe normalized units)
├── segments.csv      # t_unix_start, t_unix_end, label
│                     #   brushing labels: {upper_left, upper_right,
│                     #                     lower_left, lower_right}
│                     #   activity labels: {drinking_water,
│                     #                     washing_face, combing_hair}
└── metadata.json     # participant, devices, config, durations,
                      #   tile_layout, activity_layout, segments,
                      #   imu.sample_count, imu.last_sample_t
```

All timestamps are **`time.time()` seconds (Unix epoch, UTC)** so any
two streams can be aligned by sorting on `t_unix`.

`segments.csv` is the **labeled-data ground truth**: each row is one
brushing window the participant explicitly attributed to a quadrant by
tapping a tile. Continuous recording is also retained so post-hoc
relabeling stays possible.

`keypoints.csv` is the **landmark substrate** for downstream modeling.
Saving full 21 × (x, y) pixel coordinates per frame is on by default —
derived features like the three angles in `angles.csv` are computed
from only 5 of the 21 landmarks and lose information that can never
be recovered once it's not on disk. Pass `--no-keypoints` to opt out
(only do this if disk pressure is a real constraint; the file is
~50 MB/hour). The upstream ONNX hand-landmark model returns 2D pixel
coordinates only — there is no z dimension.

**Per-hand row layout.** Both `keypoints.csv` and `angles.csv` write
one row per detected hand per frame, with a `hand` column ("L" or
"R"). During the brushing phase the worker tracks one hand only
(legacy single-hand behavior, matches `pi_deploy`); during the
negative-activity phase it tracks up to two hands because activities
like washing face naturally involve both. So a frame produces:

* 1 row when no hand is detected (placeholder, blank `hand` column,
  `valid=0` in angles)
* 1 row when one hand is detected (brushing phase, or activities with
  one hand visible)
* 2 rows when two hands are detected (activities phase, both visible)

To slice for the brushing classifier (which expects the IMU-wearing
hand only), filter by the recorded `imu_wrist` from `metadata.json`:

```python
kp = pd.read_csv("keypoints.csv")
brushing_only = kp[kp.hand == imu_wrist]   # "L" or "R"
```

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
ground-truth capture, not live inference. The two angles in
`angles.csv` are derived purely from the 21 hand landmarks:

* `wrist_pitch_deg` — angle of `wrist → middle MCP` in the image plane.
* `wrist_roll_deg`  — angle of `index MCP → pinky MCP` (the across-
  knuckle line, which is parallel to a held brush handle in a normal
  closed-fist grip).

A previous `brush_yaw_deg` column was removed: it derived from
`index_mcp → index_tip`, but under a real brushing grip the index
finger curls around the handle, so that vector points nowhere near
the brush. The MLP can rediscover any useful brush-axis feature from
the raw landmark coordinates in `keypoints.csv`.

## IMU orientation

`imu.csv` adds three derived columns alongside the raw 6-axis values:

* `roll_deg`, `pitch_deg` — from gravity each accelerometer sample.
  Stable, no drift, but corrupted by linear acceleration during
  brushing motion.
* `yaw_deg` — integrated gyro_z, **drifts**. Reset to 0 at session
  start; treat as a coarse heading hint, not absolute orientation.

The raw `ax/ay/az/gx/gy/gz` columns are the source of truth — re-derive
orientation in post with whatever filter you prefer (Madgwick,
Mahony, complementary, EKF…) if you need accuracy.

**Per-row layout caveat:** rows are one BLE notification each, tagged
in the `sensor` column as `"acc"` or `"gyro"`. The unused 3 axes in
each row are written as literal `0` (not blank). To reconstruct the
two continuous streams, split by `sensor`:

```python
df = pd.read_csv("imu.csv")
acc  = df[df.sensor == "acc"][["t_unix", "epoch_ms", "ax_g", "ay_g", "az_g"]]
gyro = df[df.sensor == "gyro"][["t_unix", "epoch_ms", "gx_dps", "gy_dps", "gz_dps"]]
```

Alignment uses `epoch_ms` (device clock, no BLE jitter) for relative
intervals and `t_unix` (host clock) to anchor the absolute zero.

**Mid-session BLE drops are detectable.** A `metawear` `on_disconnect`
handler flips `connected = False` if the puck dies, and
`metadata.json:devices.imu` records `sample_count` and `last_sample_t`
so a session that lost the puck halfway is obvious without reading
the CSV.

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
  (default 30 s) and `countdown_seconds` (default 3 s) in `config.py`.
* **Skip keypoint export:** pass `--no-keypoints` if you really don't
  want `keypoints.csv` (default is on).
* **Quadrant labels:** the canonical list lives in `config.QUADRANTS`.
  Change the human-readable label freely; if you change a key, update
  any post-processing that filters `segments.csv` by it.
* **Cached device selections:** camera name, mic name, and IMU MAC
  cache to `~/.cache/data_collection/`. Use `--imu-rescan` to force a
  fresh BLE scan; `--camera <name|index>` and `--mic <name|index>` to
  override the cached selection.
