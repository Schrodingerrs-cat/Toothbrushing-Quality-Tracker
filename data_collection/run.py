#!/usr/bin/env python3
"""Entry point for the multimodal toothbrushing data-collection app.

  python run.py                              # zero flags — auto-loads everything from cache
  python run.py --camera 2                   # override: use /dev/video2 (numeric)
  python run.py --camera "USB Camera"        # override: match by v4l2 name
  python run.py --mic "USB Composite"        # override: match by sounddevice name
  python run.py --audio-gain 12              # louder software gain (default 8)
  python run.py --imu-mac AA:BB:..           # override: skip cache, explicit MAC
  python run.py --imu-rescan                 # drop cached MAC, BLE-scan fresh
  python run.py --output ./somewhere         # change output root

Cached selections live under ~/.cache/data_collection/:

  imu_mac.txt          last successful BLE scan / explicit override
  video_device.txt     last camera the user picked in the device-check UI
  audio_device.txt     last mic the user picked in the device-check UI

So the typical flow is:
  1. First run, no cache → scan BLE for IMU; user picks camera + mic in UI;
     all three are persisted as soon as they're confirmed.
  2. Every later run, no flags → cache is loaded, BLE scan is skipped, the
     camera + mic dropdowns auto-select the previous choices.

To swap devices mid-project: pass --imu-rescan (puck) or pick a
different option in the dropdown (camera/mic — saved on selection).

The flow is:

  ConsentDialog → MainWindow → (per-session folder is created on Start)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import AppConfig
from .utils.device_cache import (
    clear_imu_mac, load_audio_name, load_imu_mac, load_video_name,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multimodal toothbrushing data collection")
    p.add_argument("--camera", type=str, default=None,
                   help="Camera index (e.g. 2) OR name substring (e.g. 'USB Camera'). Overrides cache.")
    p.add_argument("--mic", type=str, default=None,
                   help="Mic index (e.g. 4) OR name substring (e.g. 'USB Composite'). Overrides cache.")
    p.add_argument("--imu-mac", type=str, default=None,
                   help="MetaMotion S MAC (overrides cache; skips BLE scan)")
    p.add_argument("--imu-rescan", action="store_true",
                   help="Drop the cached MAC and BLE-scan fresh (use after swapping puck)")
    p.add_argument("--output", type=Path, default=None,
                   help="Output root directory")
    p.add_argument("--keypoints", dest="keypoints", action="store_true", default=None,
                   help="Save all 21 hand keypoints per frame (default: on)")
    p.add_argument("--no-keypoints", dest="keypoints", action="store_false",
                   help="Skip saving keypoints.csv (angles.csv only)")
    p.add_argument("--audio-gain", type=float, default=None,
                   help="Mic digital gain multiplier before WAV write (default from config)")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()

    # Camera resolution order:
    #   1. --camera flag: int → index, string → name (always wins).
    #   2. cached video_device name from prior selection.
    #   3. config default (index 0, no name).
    if args.camera is not None:
        try:
            cfg.video.device_index = int(args.camera)
            cfg.video.device_name = None
        except ValueError:
            cfg.video.device_name = args.camera
    else:
        cached = load_video_name()
        if cached:
            cfg.video.device_name = cached

    # Mic resolution order: same shape as camera.
    if args.mic is not None:
        try:
            cfg.audio.device_index = int(args.mic)
            cfg.audio.device_name = None
        except ValueError:
            cfg.audio.device_name = args.mic
    else:
        cached = load_audio_name()
        if cached:
            cfg.audio.device_name = cached

    # IMU MAC resolution order:
    #   1. --imu-rescan: force fresh scan, drop any cache.
    #   2. --imu-mac:    explicit override always wins over cache.
    #   3. cached MAC:   from a prior successful scan (auto-discovered).
    #   4. None:         scan on launch (one-time per device).
    if args.imu_rescan:
        clear_imu_mac()
    if args.imu_mac is not None:
        cfg.imu.mac_address = args.imu_mac
    elif not args.imu_rescan:
        cached = load_imu_mac()
        if cached:
            cfg.imu.mac_address = cached

    if args.output is not None:
        cfg.output_root = args.output
    if args.keypoints is not None:
        cfg.angles.save_keypoints = args.keypoints
    if args.audio_gain is not None:
        cfg.audio.digital_gain = args.audio_gain
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    return cfg


def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    # Import Qt lazily so `python -c "import data_collection.run"` works
    # in an environment without a display.
    from PyQt5.QtWidgets import QApplication
    from .ui.consent_dialog import ConsentDialog
    from .ui.main_window import MainWindow
    from .ui.theme import APP_QSS

    app = QApplication(sys.argv)
    # Apply the light theme at application level so QMessageBox and
    # other system dialogs inherit readable colours.
    app.setStyleSheet(APP_QSS)
    consent_dlg = ConsentDialog(eye_blur_default=cfg.privacy.eye_blur_default)
    if consent_dlg.exec_() != consent_dlg.Accepted:
        return 0
    consent = consent_dlg.result_payload()
    assert consent is not None

    win = MainWindow(cfg, consent)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
