# Data Collection — New Machine Setup

Steps to get `data_collection/` running on a fresh PC, including BLE
connection to the MbientLab MetaMotion S IMU.

Target OS: Linux (Ubuntu / Debian). Notes for other OSes at the bottom.

## 1. Python dependencies

From the project root:

```bash
cd data_collection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

What this installs:

| Package | Why |
|---|---|
| `PyQt5` | UI shell |
| `opencv-python` | Camera capture, frame I/O |
| `numpy` | Array math |
| `sounddevice`, `soundfile` | USB mic capture (PortAudio backend) |
| `onnxruntime` | Hand-landmark ONNX inference |
| `metawear` | MetaMotion S BLE SDK (Linux/Windows; not on macOS) |
| `mediapipe` | Optional — nicer face/eye detector for eye-blur. Falls back to OpenCV Haar cascade if missing. |

Python 3.10 is the tested version. 3.11 works. `mediapipe` does not
publish wheels for 3.12+, so on newer Pythons it will silently skip.

## 2. ONNX model files (required for hand pipeline)

The hand-pose stage reuses the palm + landmark models from `pi_deploy/`.
**If you only downloaded `data_collection/`, the hand overlay will fail
to load.** Make sure these two files exist next to it:

```
<repo>/pi_deploy/model/palm_detection_full_inf_post_192x192.onnx
<repo>/pi_deploy/model/hand_landmark_sparse_Nx3x224x224.onnx
```

No model files are duplicated — `data_collection` reads them directly
from the `pi_deploy` tree.

## 3. System packages for BLE (IMU)

The `metawear` SDK uses `warble` under the hood, which talks to BlueZ
on Linux. Install the BlueZ stack and headers:

```bash
sudo apt update
sudo apt install -y bluetooth bluez libbluetooth-dev libglib2.0-dev
sudo systemctl enable --now bluetooth
```

Verify the Bluetooth adapter is up:

```bash
sudo systemctl status bluetooth     # "active (running)"
hciconfig                            # should list hci0 as "UP RUNNING"
```

If `hci0` shows `DOWN`:

```bash
sudo hciconfig hci0 up
```

## 4. Run Python without sudo for BLE scans

BLE scanning needs `CAP_NET_RAW` + `CAP_NET_ADMIN`. Either run the app
with `sudo`, or grant the capabilities to your Python interpreter once:

```bash
sudo setcap 'cap_net_raw,cap_net_admin+eip' $(readlink -f $(which python3))
```

Re-run that command if you upgrade Python or rebuild the venv.

## 5. Connect to the MetaMotion S

The IMU MAC is fixed per device. Our puck:

```
DD:1B:C2:D0:75:A4
```

Pass it directly to skip BLE discovery (discovery is the most failure-
prone step):

```bash
python3 -m data_collection.run --imu-mac DD:1B:C2:D0:75:A4
```

On a brand-new puck whose MAC you don't know, omit the flag and let the
app scan. To force a fresh scan after the MAC has been cached:

```bash
python3 -m data_collection.run --imu-rescan
```

### If the puck won't connect

1. Restart Bluetooth: `sudo systemctl restart bluetooth`
2. Press the MetaMotion button once to wake/re-advertise it
3. Confirm the puck isn't already paired to another host (phone app,
   another laptop) — it advertises to one host at a time
4. As a last resort, `--imu-rescan` to redo discovery

The app degrades gracefully: if the IMU fails, recording continues
without it and the missing stream is flagged in `metadata.json`.

## 6. Pick the right camera and mic

Cached device selections live in `~/.cache/data_collection/`. On a new
machine these caches don't exist, so the first launch may try a wrong
default.

```bash
# List by index — try 0, 1, 2, 3 if the preview is black
python3 -m data_collection.run --camera 2

# By substring of the device name (sounddevice format)
python3 -m data_collection.run --mic "USB Audio"
```

Known quirk on the original laptop: built-in camera was index 2/3, not
0. Analog mic input wanted 48 kHz rather than the 16 kHz default; if
audio sounds wrong, set `AudioConfig.sample_rate = 48000` in
`config.py`.

## 7. Smoke test before recording

Import-only test (no Qt window, no devices):

```bash
python3 -c "import data_collection.run"
```

If that imports cleanly, the Python side is fine. Then the full UI:

```bash
python3 -m data_collection.run --imu-mac DD:1B:C2:D0:75:A4
```

The device-check screen lights up each modality as it sees signal
(tap the mic, wiggle the puck, wave a hand in front of the camera).
Camera + mic must be green to continue; IMU is recommended but the
Continue button doesn't require it.

## Notes for other OSes

* **Windows.** `metawear` wheels exist for Windows x86_64. BLE goes
  through the OS stack — no BlueZ. Skip step 3, but pair the puck once
  via Windows Settings → Bluetooth so the OS knows it.
* **macOS.** `metawear` does **not** ship a macOS wheel (see the
  `platform_system != "Darwin"` marker in `requirements.txt`). The
  rest of the app runs, but IMU capture won't. Use a Linux/Windows
  machine for full multimodal sessions.
