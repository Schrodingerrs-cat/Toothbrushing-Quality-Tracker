# Pi Deploy — Toothbrush Tracker for Raspberry Pi Zero 2W

Self-contained deployment package: CNN toothbrush detection + hand gesture landmark tracking + brushing quality session monitor.

## Architecture

```
Frame → CNN Brush Detection (every frame while SCANNING)
            ↓ brush found
        Hand Gesture Pipeline (palm detection + 21-point hand landmarks)
            ↓
        Zone/Motion/Grip classification → Session quality monitor
            ↓ brush lost (periodic recheck fails)
        Back to SCANNING (hand pipeline stops)
```

CNN runs first. Hand gesture pipeline only fires once toothbrush is detected. Saves compute during SCANNING phase.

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
cd /home/pi/pi_deploy   # or wherever you copied this folder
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
sudo tee /etc/systemd/system/toothbrush.service << 'EOF'
[Unit]
Description=Toothbrush Tracker
After=multi-user.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/pi_deploy
ExecStart=/home/pi/pi_deploy/.venv/bin/python run.py --framebuffer
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl enable toothbrush
sudo systemctl start toothbrush
```

## Running

```bash
cd /home/pi/pi_deploy
source .venv/bin/activate

# Framebuffer display (HDMI, no desktop needed) — recommended
python run.py --framebuffer

# Headless (terminal output only, SSH)
python run.py --headless

# X11 display (needs desktop, VNC, etc.)
python run.py --display

# Lower resolution for more FPS
python run.py --framebuffer -wi 240 -he 180

# Skip brush detection (hand pipeline always on)
python run.py --framebuffer --toothbrush-model none

# Use TFLite model instead of ONNX (if available)
python run.py --framebuffer --toothbrush-model models/detector_v3_mobilenet_160_float32.tflite
```

### Key flags

| Flag | Default | Description |
|------|---------|-------------|
| `-wi` / `-he` | 320 / 240 | Camera resolution |
| `--toothbrush-conf` | 0.3 | CNN confidence threshold |
| `--palm-every-n` | 5 | Run palm detection every N frames (skip between) |
| `--recheck-interval` | 90 | Re-verify brush every N frames while TRACKING |
| `--recheck-miss-limit` | 3 | Consecutive misses before dropping to SCANNING |
| `--hand-speed-thresh` | 1.5 | Minimum hand motion (px/frame) to count as brushing |
| `--threads` | 4 | ONNX intra-op threads (4 = all Pi Zero cores) |

## Expected FPS

| Phase | Estimated FPS on Pi Zero 2W |
|-------|-----------------------------|
| SCANNING (CNN only) | ~12-17 FPS |
| TRACKING (CNN cached + hand pipeline) | ~5-8 FPS |
| TRACKING with `--palm-every-n 10` | ~7-10 FPS |

## File structure

```
pi_deploy/
├── run.py                    # Main entry point
├── display.py                # Framebuffer display class
├── requirements.txt
├── README.md
├── models/                   # Toothbrush CNN models
│   ├── detector_v3_lowlight_160.onnx
│   ├── detector_v3_mobilenet_160.onnx
│   └── detector_v3_mobilenet_160_float32.tflite
├── model/                    # Hand gesture ONNX models
│   ├── palm_detection/
│   ├── hand_landmark/
│   ├── keypoint_classifier/
│   └── point_history_classifier/
├── tracking/                 # v3 tracking pipeline
│   ├── pipeline.py
│   ├── detector.py
│   ├── state_machine.py
│   ├── kalman_tracker.py
│   └── ...
├── utils/                    # Shared utilities
│   ├── brushing_session.py
│   ├── hud.py
│   ├── toothbrush_tracking.py
│   └── ...
└── logs/                     # Session reports (JSON + PNG)
```

## Troubleshooting

**"No module named onnxruntime"**: Make sure you're in the venv and installed requirements. On Pi Zero 2W 64-bit, `pip install onnxruntime` should work directly.

**Camera not found**: Run `v4l2-ctl --list-devices` to find the right device number. Use `-d 1` if default doesn't work.

**Framebuffer "Permission denied"**: Run with `sudo` or add user to `video` group: `sudo usermod -a -G video pi`

**Very low FPS**: Try `--palm-every-n 10` or `-wi 240 -he 180`. Set CPU governor to `performance`.

**Out of memory (512MB)**: Close any other processes. The hand models use ~100MB. With opencv + numpy overhead, total is ~200-250MB.
