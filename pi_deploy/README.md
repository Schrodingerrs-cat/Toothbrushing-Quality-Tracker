# Pi Deploy — Toothbrush Tracker for Raspberry Pi Zero 2W

Self-contained deployment package: CNN toothbrush detection + 21-point hand-landmark tracking + brushing-quality session monitor. Targets headless operation on a Pi Zero 2W with framebuffer output direct to HDMI.

## Architecture

```
Frame → CNN Brush Detection (every frame while SCANNING)
            ↓ brush found
        Palm detection (every N frames) → 21-point hand landmarks
            ↓
        Zone / Motion / Grip classification → ADA session monitor
            ↓ brush lost (periodic recheck fails)
        Back to SCANNING (hand pipeline stops)
```

CNN runs first. Hand pipeline only fires once a toothbrush is detected — saves compute during SCANNING. Brush-gate state machine flips back to SCANNING after `--recheck-miss-limit` consecutive recheck failures.

### What the pipeline outputs, per frame

- **Zone** — one of `upper/left_molars`, `upper/right_molars`, `lower/left_molars`, `lower/right_molars` (4-zone canonical). Decided from landmark visibility: PIP-span ratio `‖lm[6]-lm[18]‖ / ‖lm[9]-lm[0]‖` picks side (≥ 0.55 → left), and screen-y delta `(lm[18].y-lm[6].y)+(lm[17].y-lm[5].y)` picks jaw (> 0 → upper). Smoothed by a 15-frame majority vote. Full derivation in `docs/tracking_report.docx`.
- **Motion** — `stationary` / `horizontal_scrub` / `vertical_stroke` / `circular` / `mixed` from a 20-frame sliding window over tilt/swing/roll angles.
- **Grip** — confidence score ∈ [0,1] from finger-curl geometry; the session monitor uses it to suppress zone updates when the hand isn't actually holding a brush.
- **Brush overlay** — pose of the brush handle/head, fitted by PCA through PIP joints {6, 10, 14, 18} and laterally offset (the handle runs parallel to the PIP line, not coincident with it).
- **Session report** — written to `logs/last_report.{json,png}` on clean exit (Ctrl-C). Tracks per-zone dwell, motion distribution, and total brushing time against the ADA 2-minute / 30-s-per-zone target.

## Recommended RPi OS

**Raspberry Pi OS Lite (Bookworm) — 64-bit (aarch64)**

- Release: `2024-11-19` or newer
- Image: `2024-11-19-raspios-bookworm-arm64-lite.img.xz`
- Download: https://www.raspberrypi.com/software/operating-systems/
- Python: 3.11 (ships with Bookworm)
- Why Bookworm: ships with Python 3.11, has `libopenblas0` for numpy, `libatlas3-base` for OpenCV. Bullseye (older) ships Python 3.9 — onnxruntime wheels may not exist for it.
- Why 64-bit: onnxruntime only publishes `aarch64` wheels, not `armhf` (32-bit). The Pi Zero 2W supports 64-bit.
- Why Lite: no desktop = ~50MB less RAM used, less CPU contention.

### Flash the SD card

```bash
# On your laptop (Linux/Mac):
# Download the image, then:
sudo dd if=2024-11-19-raspios-bookworm-arm64-lite.img of=/dev/sdX bs=4M status=progress
sync

# Or use Raspberry Pi Imager (recommended — lets you set WiFi/SSH in advance)
```

## Setup on Pi

### 1. System dependencies

```bash
sudo apt update && sudo apt install -y \
    python3-pip python3-venv \
    libopenblas0 libatlas3-base \
    libgl1 libglib2.0-0 \
    libcamera-apps-lite
```

### 2. Python environment

```bash
cd ~/pi_deploy   # or wherever you copied this folder
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Note on onnxruntime**: if `pip install onnxruntime` fails, try:
```bash
pip install onnxruntime --extra-index-url https://google-coral.github.io/py-repo/
# or build from source — but this is slow on Pi Zero
```

### 3. Camera setup

```bash
# Enable camera in raspi-config
sudo raspi-config
# → Interface Options → Camera → Enable → Reboot

# Test camera
libcamera-still -o test.jpg
# For legacy camera (V4L2):
v4l2-ctl --list-devices
```

### 4. Performance tuning

```bash
# Set CPU governor to performance (no frequency scaling)
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# Optional: overclock to 1.3 GHz (needs heatsink!)
# Edit /boot/firmware/config.txt:
#   arm_freq=1300
#   over_voltage=4
#   gpu_freq=500

# Disable bluetooth (saves CPU interrupts)
sudo systemctl disable bluetooth
```

### 5. Auto-start on boot (optional)

```bash
# Create systemd service
sudo tee /etc/systemd/system/toothbrush@.service << 'EOF'
[Unit]
Description=Toothbrush Tracker
After=multi-user.target

[Service]
Type=simple
User=%i
WorkingDirectory=/home/%i/pi_deploy
ExecStart=/home/%i/pi_deploy/.venv/bin/python run.py --framebuffer
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl enable toothbrush@aryan   # replace 'aryan' with your user
sudo systemctl start  toothbrush@aryan
```

### Syncing code updates from a dev machine

```bash
# From the repo root on your laptop — the /./ is the --relative anchor,
# so files land at ~/pi_deploy/... on the Pi.
rsync -az --relative \
    pi_deploy/./run.py \
    pi_deploy/./utils/toothbrush_tracking.py \
    aryan@RoboCare.local:~/pi_deploy/

# Purge stale bytecode after touching any module — mismatched .pyc files
# have bitten this project before.
ssh aryan@RoboCare.local 'find ~/pi_deploy -type d -name __pycache__ -exec rm -rf {} +'
```

## Running

```bash
cd ~/pi_deploy
source .venv/bin/activate

# Framebuffer display (HDMI, no desktop needed) — recommended
python run.py --framebuffer

# Headless (terminal output only, SSH)
python run.py --headless

# X11 display (needs desktop, VNC, etc.)
python run.py --display

# Lower resolution for more FPS
python run.py --framebuffer -wi 240 -he 180

# Live-tune CNN confidence (default 0.3 is tight for low-light models)
python run.py --framebuffer --toothbrush-conf 0.15

# Skip brush detection (hand pipeline always on)
python run.py --framebuffer --toothbrush-model none

# Use TFLite model instead of ONNX (if available)
python run.py --framebuffer --toothbrush-model models/detector_v3_mobilenet_160_float32.tflite

# Dump per-frame zone-classifier signals for analysis
python run.py --framebuffer --debug-zone 2>&1 | tee /tmp/zone_trace.log
```

Session report (per-zone dwell, motion mix, total time) is written to `logs/last_report.{json,png}` when you Ctrl-C out cleanly.

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `-d` / `--device` | 0 | Camera index (`/dev/videoN`) |
| `-wi` / `-he` | 320 / 240 | Camera resolution |
| `--framebuffer` | off | Render to `/dev/fb0` (no X11 needed) |
| `--headless` | off | No rendering; terminal-only |
| `--display` | off | OpenCV window (needs X / VNC) |
| `--display-every-n` | 1 | Skip framebuffer updates to trade UI smoothness for FPS |
| `--toothbrush-model` | `models/detector_v3_lowlight_160.onnx` | `.onnx` / `.tflite` path, or `none` |
| `--toothbrush-conf` | 0.3 | CNN confidence threshold (0.15 works well for low-light) |
| `--toothbrush-img-size` | 160 | CNN input size — must match the model |
| `--tracker` | `none` | Classical tracker between CNN calls (`none`/`optflow`/`orb`/`mosse`/`kcf`) |
| `--no-kalman` | off | Disable Kalman smoothing on the CNN bbox |
| `--palm-every-n` | 5 | Run palm detection every N frames (skip between) |
| `--recheck-interval` | 90 | Re-verify brush every N frames while TRACKING |
| `--recheck-miss-limit` | 3 | Consecutive misses before dropping to SCANNING |
| `--hand-speed-thresh` | 1.5 | Min hand motion (px/frame) to count as brushing |
| `--brush-head-extend` | 1.5 | Brush-head length past index MCP, in knuckle-line units |
| `--brush-handle-extend` | 0.8 | Brush-handle length past pinky MCP, in knuckle-line units |
| `--threads` | 4 | ONNX intra-op threads (4 = all Pi Zero cores) |
| `--metrics-interval` | 2.0 | Seconds between `[perf]` log lines (0 disables) |
| `--no-grabber` | off | Synchronous `cap.read()` instead of threaded grabber (debug A/B) |
| `--debug-zone` | off | Print per-frame zone-classifier signals (span ratio, y-deltas, etc.) |

## Expected FPS (Pi Zero 2W, measured 2026-04-17)

| Phase | FPS | Dominant cost |
|-------|-----|---------------|
| SCANNING (CNN only) | ~12–17 | `cnn ≈ 130–155 ms` |
| TRACKING (`--palm-every-n 5`) | ~4–6 | `palm ≈ 510 ms` (every 5th frame) + `lm ≈ 345 ms` |
| TRACKING (`--palm-every-n 10`) | ~6–8 | `palm` amortised further; landmark becomes dominant |

Capture-drop rate of ~75 % on TRACKING is expected — the threaded grabber pulls at camera rate while the pipeline consumes at inference rate; dropped frames are stale duplicates. It is not an error.

## File structure

```
pi_deploy/
├── run.py                       # Main entry point
├── display.py                   # /dev/fb0 framebuffer display class
├── requirements.txt
├── README.md
├── models/                      # Toothbrush CNN models
│   ├── detector_v3_lowlight_160.onnx        # default
│   ├── detector_v3_lowlight_160_int8.onnx
│   ├── detector_v3_mobilenet_160.onnx
│   └── detector_v3_mobilenet_160_float32.tflite
├── model/                       # Hand-gesture ONNX models
│   ├── palm_detection/
│   ├── hand_landmark/
│   ├── keypoint_classifier/
│   └── point_history_classifier/
├── tracking/                    # v3 brush-tracking pipeline
│   ├── pipeline.py
│   ├── detector.py
│   ├── state_machine.py         # brush-gate SCANNING ↔ TRACKING
│   ├── kalman_tracker.py
│   └── ...
├── utils/
│   ├── brushing_session.py      # ADA session accumulator (4 zones × 30 s)
│   ├── toothbrush_tracking.py   # classify_tooth_zone, brush overlay, motion/grip
│   ├── math_utils.py            # landmark helpers (as_xyz, normalize_vec, cross3)
│   ├── hud.py                   # framebuffer HUD composition
│   ├── perf.py                  # StageTimer, FrameGrabber
│   ├── cvfpscalc.py
│   └── utils.py
├── tools/
│   ├── build_tracking_report.py # regenerate docs/tracking_report.docx
│   └── quantize_onnx.py         # CNN INT8 quantisation helper
├── docs/
│   ├── tracking_report.docx     # Math, figures, and §9 revision notes
│   └── _figs/
└── logs/                        # Session reports (JSON + PNG)
```

## Troubleshooting

**"No module named onnxruntime"**: Make sure you're in the venv and installed `requirements.txt`. On Pi Zero 2W 64-bit, `pip install onnxruntime` works directly.

**Camera not found / V4L2 open error**: Run `v4l2-ctl --list-devices` to find the right device index. Try `-d 1`. If using a CSI camera on Bookworm, also enable the legacy V4L2 shim (`sudo raspi-config` → Interface → Legacy Camera).

**Framebuffer "Permission denied"**: Add the user to the `video` group once, then log out / back in:
```bash
sudo usermod -a -G video $USER
```

**Screen stays frozen after Ctrl-C**: The shutdown message already says what to do — unbind and re-bind the virtual console so the kernel redraws:
```bash
sudo sh -c 'echo 0 > /sys/class/vtconsole/vtcon1/bind; echo 1 > /sys/class/vtconsole/vtcon1/bind'
```

**Stale `.pyc` after rsync / git pull**: Python caches compiled modules under `__pycache__`. If a code change doesn't seem to take effect on the Pi (old class still imported, old zone count printed, etc.) purge the caches:
```bash
find ~/pi_deploy -type d -name __pycache__ -exec rm -rf {} +
```

**Zone stuck in one quadrant**: Run with `--debug-zone` and check `span_ratio` and `y_delta` traces per frame. `span_ratio` should be ≥ 0.55 when brushing the left side of the mouth and < 0.55 when brushing the right side (right-handed user). If not, tune `_SIDE_SPAN_THRESHOLD` in `utils/toothbrush_tracking.py`. Full protocol and trace interpretation in `docs/tracking_report.docx` §9.

**Very low FPS**: Try `--palm-every-n 10` or `-wi 240 -he 180`. Set the CPU governor to `performance` (see "Performance tuning"). Palm detection is currently the dominant cost (~500 ms); see the TODO list for planned optimisations.

**High capture-drop rate (`drop=X(75%)` in `[perf]`)**: Expected while TRACKING. See "Expected FPS" above.

**Out of memory (512 MB)**: Close any other processes. The hand models use ~100 MB; with OpenCV + numpy overhead the total is ~200–250 MB. The CNN INT8 variant (`detector_v3_lowlight_160_int8.onnx`) trims another ~30 MB if needed.

## TODO

- **Zone classifier — LL hysteresis.** 2026-04-17 traces show y6_18 on the lower-left phase hovering between −7 and +2, which sits right on the jaw decision boundary. Not a problem today, but if LL is undercounted in longer sessions, add a small deadband in `classify_tooth_zone` (e.g. require `|y_delta| > 3` to flip; hold previous jaw in the dead zone).
- **Right-side upper/lower rule.** No dedicated rule needed — the same `y_delta` sum (≈ +22 for UR, ≈ −18 for LR from the 2026-04-17 trace) separates cleanly. The "placeholder" comment in `classify_tooth_zone` can be deleted once the code is re-read.
- **Palm-detection latency (~500 ms).** Two optimizations worth trying when FPS becomes the priority:
  - Tighter crop of the palm input once a hand is locked (no accuracy cost; hand briefly exits ROI → recovered on next palm call).
  - Skip palm entirely while landmark-bbox center stays within a tolerance, bounded by a max-consecutive-skip counter. Mild accuracy cost if landmark model drifts silently — gate with a sanity check on landmark jump magnitude.
- **Unused `--debug-zone` traces.** Flag and print path are still wired. Leave in place; useful next time a zone-classifier issue needs characterising from live data.
