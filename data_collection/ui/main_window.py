"""Top-level window. Owns the long-lived recorders and walks the
participant through the two pages of the flow:

    DeviceCheckPage  →  LabeledSessionPage

The recorders are constructed once and shared by both pages, so the
ONNX hand-pose models load once and the IMU connection is preserved
across the page switch.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import QMainWindow, QStackedWidget

from ..acquisition.angles import AnglesExtractor
from ..acquisition.audio import AudioRecorder
from ..acquisition.imu import ImuRecorder
from ..acquisition.video import VideoRecorder
from ..config import AppConfig
from .consent_dialog import ConsentResult
from .device_check import DeviceCheckPage
from .labeled_session import LabeledSessionPage


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig, consent: ConsentResult) -> None:
        super().__init__()
        self.setWindowTitle("Toothbrushing — Multimodal Data Collection")
        self.resize(1280, 800)
        # The light theme is applied at QApplication level (see run.py)
        # so all child widgets and system dialogs inherit it.

        self.cfg = cfg
        self.consent = consent

        # Long-lived recorders — shared across pages. Output dirs are
        # placeholders here; the labeled-session page repoints them once
        # the per-session folder is created.
        self.video = VideoRecorder(
            cfg.video, cfg.privacy, out_dir=Path("."), eye_blur=consent.eye_blur,
        )
        self.audio = AudioRecorder(cfg.audio, out_dir=Path("."))
        self.imu = ImuRecorder(cfg.imu, out_dir=Path("."))
        # Angles needs the camera frame size — pass nominal dimensions
        # from config and let the worker tolerate per-frame variance.
        self.angles = AnglesExtractor(
            cfg.angles, out_dir=Path("."),
            frame_size=(cfg.video.width, cfg.video.height),
        )

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.device_page = DeviceCheckPage(
            cfg, self.video, self.audio, self.imu, self.angles,
        )
        self.session_page = LabeledSessionPage(
            cfg, consent, self.video, self.audio, self.imu, self.angles,
        )
        self.stack.addWidget(self.device_page)
        self.stack.addWidget(self.session_page)

        self.device_page.ready.connect(self._on_device_check_ready)
        self.device_page.cancelled.connect(self.close)
        self.session_page.finished.connect(self.close)

    def _on_device_check_ready(self) -> None:
        self.device_page.shutdown()
        self.stack.setCurrentWidget(self.session_page)
        if not self.session_page.begin_session():
            self.close()

    def closeEvent(self, ev) -> None:  # noqa: N802 (Qt signature)
        try:
            self.session_page.shutdown()
        except Exception:
            pass
        try:
            self.device_page.shutdown()
        except Exception:
            pass
        for r in (self.angles, self.audio, self.video, self.imu):
            try:
                r.stop()
            except Exception:
                pass
        super().closeEvent(ev)
