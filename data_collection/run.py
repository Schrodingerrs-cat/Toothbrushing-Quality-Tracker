#!/usr/bin/env python3
"""Entry point for the multimodal toothbrushing data-collection app.

  python run.py                       # full UI flow
  python run.py --camera 1            # use /dev/video1
  python run.py --imu-mac AA:BB:..    # skip BLE scan, connect direct
  python run.py --output ./somewhere  # change output root

The flow is:

  ConsentDialog → MainWindow → (per-session folder is created on Start)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import AppConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multimodal toothbrushing data collection")
    p.add_argument("--camera", type=int, default=None,
                   help="Camera /dev/videoN index (default: from config)")
    p.add_argument("--imu-mac", type=str, default=None,
                   help="MetaMotion S MAC address (skip scan)")
    p.add_argument("--output", type=Path, default=None,
                   help="Output root directory")
    p.add_argument("--keypoints", action="store_true",
                   help="Also save all 21 hand keypoints per frame")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    if args.camera is not None:
        cfg.video.device_index = args.camera
    if args.imu_mac is not None:
        cfg.imu.mac_address = args.imu_mac
    if args.output is not None:
        cfg.output_root = args.output
    if args.keypoints:
        cfg.angles.save_keypoints = True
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

    app = QApplication(sys.argv)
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
