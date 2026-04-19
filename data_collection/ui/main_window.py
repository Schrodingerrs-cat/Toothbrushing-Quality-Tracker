"""Main operator window — live previews, device checks, recording.

Layout:

  ┌──────────────────────────────────┬────────────────────────────────┐
  │                                  │ Device status                  │
  │     CAMERA PREVIEW               │   ● Camera                     │
  │                                  │   ● Microphone                 │
  │                                  │   ● IMU                        │
  │                                  │                                │
  │                                  │ [Check camera] [Check mic]     │
  │                                  │ [Check IMU]                    │
  │                                  ├────────────────────────────────┤
  │                                  │ Audio level                    │
  │                                  │ ███████░░░░                    │
  │                                  │ IMU (live)                     │
  │                                  │ ~~~~~~~~ accel xyz             │
  │                                  ├────────────────────────────────┤
  │                                  │ Brushing prompt                │
  │                                  │   "Upper Right (outer)"        │
  │                                  │   region 1 / 6   8.2 s left    │
  ├──────────────────────────────────┴────────────────────────────────┤
  │ ☐ Blur eyes  [Start recording]  [Stop]   Session: not started     │
  └───────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QCheckBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from ..acquisition.angles import AnglesExtractor
from ..acquisition.audio import AudioRecorder
from ..acquisition.imu import ImuRecorder
from ..acquisition.video import VideoRecorder
from ..config import AppConfig
from ..protocol.brushing import BrushingProtocol
from ..storage.session import Session
from .consent_dialog import ConsentResult
from .widgets import AudioMeter, IMUPlot, StatusLight, VideoPreview


# UI tick rate (Hz). 20 Hz is smooth enough for a video preview without
# starving the capture threads.
UI_HZ = 20


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig, consent: ConsentResult) -> None:
        super().__init__()
        self.setWindowTitle("Toothbrushing — Multimodal Data Collection")
        self.resize(1180, 720)

        self.cfg = cfg
        self.consent = consent

        self.video = VideoRecorder(cfg.video, cfg.privacy,
                                    out_dir=Path("."),  # set per-session
                                    eye_blur=consent.eye_blur)
        self.audio = AudioRecorder(cfg.audio, out_dir=Path("."))
        self.imu = ImuRecorder(cfg.imu, out_dir=Path("."))
        self.angles: Optional[AnglesExtractor] = None
        self.protocol = BrushingProtocol(cfg.protocol)

        self.session: Optional[Session] = None
        self._recording = False

        self._build_ui()
        self._wire_buttons()

        # Start the camera preview straight away — operator wants to see
        # framing before they hit Start.
        if not self.video.open_preview():
            self.cam_status.set_state("error")
        else:
            self.cam_status.set_state("connected")

        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start(int(1000 / UI_HZ))

    # ----------------------------------------------- UI layout

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        body = QHBoxLayout()
        outer.addLayout(body, stretch=1)

        # Left: video preview
        self.preview = VideoPreview()
        body.addWidget(self.preview, stretch=3)

        # Right: status + meters + protocol
        right = QVBoxLayout()
        body.addLayout(right, stretch=2)

        # Device status box
        status_box = QGroupBox("Device status")
        status_layout = QVBoxLayout(status_box)
        self.cam_status = StatusLight("Camera")
        self.mic_status = StatusLight("Microphone")
        self.imu_status = StatusLight("IMU")
        for w in (self.cam_status, self.mic_status, self.imu_status):
            status_layout.addWidget(w)
        check_row = QHBoxLayout()
        self.btn_check_cam = QPushButton("Check camera")
        self.btn_check_mic = QPushButton("Check microphone")
        self.btn_check_imu = QPushButton("Check IMU")
        for b in (self.btn_check_cam, self.btn_check_mic, self.btn_check_imu):
            check_row.addWidget(b)
        status_layout.addLayout(check_row)
        right.addWidget(status_box)

        # Audio meter
        audio_box = QGroupBox("Audio level")
        audio_layout = QVBoxLayout(audio_box)
        self.audio_meter = AudioMeter()
        audio_layout.addWidget(self.audio_meter)
        right.addWidget(audio_box)

        # IMU live plot
        imu_box = QGroupBox("IMU (accel x/y/z)")
        imu_layout = QVBoxLayout(imu_box)
        self.imu_plot = IMUPlot()
        imu_layout.addWidget(self.imu_plot)
        right.addWidget(imu_box, stretch=1)

        # Brushing prompt
        proto_box = QGroupBox("Brushing prompt")
        proto_layout = QVBoxLayout(proto_box)
        self.prompt_label = QLabel("Press Start when all devices are connected.")
        self.prompt_label.setAlignment(Qt.AlignCenter)
        self.prompt_label.setStyleSheet("font-size: 22px; padding: 12px;")
        self.prompt_label.setWordWrap(True)
        proto_layout.addWidget(self.prompt_label)
        self.region_progress = QProgressBar()
        self.region_progress.setRange(0, 1000)
        self.region_progress.setFormat("%p% of region")
        proto_layout.addWidget(self.region_progress)
        self.session_progress = QProgressBar()
        self.session_progress.setRange(0, 1000)
        self.session_progress.setFormat("%p% of session")
        proto_layout.addWidget(self.session_progress)
        right.addWidget(proto_box)

        # Bottom controls
        ctrl = QHBoxLayout()
        self.eye_blur_box = QCheckBox("Blur eyes (locked once recording starts)")
        self.eye_blur_box.setChecked(self.consent.eye_blur)
        ctrl.addWidget(self.eye_blur_box)
        ctrl.addStretch(1)
        self.btn_start = QPushButton("Start recording")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_start.setStyleSheet("font-weight: bold; padding: 8px 16px;")
        ctrl.addWidget(self.btn_start)
        ctrl.addWidget(self.btn_stop)
        outer.addLayout(ctrl)

        self.session_label = QLabel("Session: not started")
        outer.addWidget(self.session_label)

        # Subtle separator
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        outer.addWidget(line)

    # ----------------------------------------------- wire up

    def _wire_buttons(self) -> None:
        self.btn_check_cam.clicked.connect(self._on_check_camera)
        self.btn_check_mic.clicked.connect(self._on_check_mic)
        self.btn_check_imu.clicked.connect(self._on_check_imu)
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.eye_blur_box.toggled.connect(self.video.set_eye_blur)

    # ----------------------------------------------- device checks

    def _on_check_camera(self) -> None:
        frame = self.video.grab_one()
        if frame is None:
            self.cam_status.set_state("error")
            QMessageBox.warning(self, "Camera",
                                self.video.error or "No frame received.")
        else:
            self.cam_status.set_state("connected")
            self.preview.show_frame(frame)

    def _on_check_mic(self) -> None:
        if self.audio.probe():
            self.mic_status.set_state("connected")
        else:
            self.mic_status.set_state("error")
            QMessageBox.warning(self, "Microphone",
                                self.audio.error or "Could not open mic.")

    def _on_check_imu(self) -> None:
        if not self.imu.available():
            self.imu_status.set_state("error")
            QMessageBox.warning(
                self, "IMU",
                "metawear SDK is not installed.\n\n"
                "Install with `pip install metawear` to enable IMU capture. "
                "Recording can proceed without it."
            )
            return
        ok = self.imu.probe()
        if ok:
            self.imu_status.set_state("connected")
        else:
            self.imu_status.set_state("error")
            QMessageBox.warning(self, "IMU",
                                self.imu.error or "IMU connection failed.")

    # ----------------------------------------------- record

    def _on_start(self) -> None:
        if self._recording:
            return
        # Eye-blur is now locked for consistency with the on-disk video.
        self.eye_blur_box.setEnabled(False)
        self.video.set_eye_blur(self.eye_blur_box.isChecked())

        self.session = Session.create(
            cfg=self.cfg,
            participant_id=self.consent.participant_id,
            eye_blur=self.eye_blur_box.isChecked(),
            consent_text=self.consent.consent_text,
        )
        out = self.session.root

        # Wire output dirs into recorders.
        self.video.out_dir = out
        self.audio.out_dir = out
        self.imu.out_dir = out

        # Angles needs the camera frame size — confirmed from a single grab.
        sample = self.video.grab_one()
        if sample is None:
            QMessageBox.critical(self, "Start failed",
                                 "No camera frames — cannot start.")
            return
        h, w = sample.shape[:2]

        try:
            self.angles = AnglesExtractor(self.cfg.angles, out, frame_size=(w, h))
            self.angles.start()
            self.video.on_frame = self.angles.enqueue
        except Exception as e:
            self.angles = None
            QMessageBox.warning(
                self, "Hand-pose pipeline",
                f"Angles will not be recorded: {e}\n\n"
                "Video, audio, and IMU will still be captured."
            )

        # Start each modality. If one fails, abort and tear down what started.
        started: list[str] = []
        try:
            self.video.start();  started.append("video")
            self.audio.start();  started.append("audio")
            self.cam_status.set_state("recording")
            self.mic_status.set_state("recording")
        except Exception as e:
            QMessageBox.critical(self, "Start failed", str(e))
            self._tear_down(started)
            return

        # IMU is optional — never blocks the session.
        if self.imu.available():
            try:
                self.imu.start()
                started.append("imu")
                self.imu_status.set_state("recording")
            except Exception as e:
                self.imu_status.set_state("error")
                QMessageBox.warning(self, "IMU",
                                    f"IMU not started: {e}\n\nContinuing without it.")
        else:
            self.imu_status.set_state("unknown")

        self.protocol.start()
        self._recording = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.session.begin_segment(self.cfg.protocol.regions[0])
        self.session_label.setText(f"Session: recording → {self.session.root.name}")

    def _on_stop(self) -> None:
        if not self._recording:
            return
        self._tear_down(["video", "audio", "imu", "angles"])
        durations = {
            "video_frames": self.video.frames_written,
            "imu_samples": self.imu.sample_count,
            "angles_frames": self.angles.frames_processed if self.angles else 0,
        }
        devices = {
            "camera": {"index": self.cfg.video.device_index,
                       "width": self.cfg.video.width,
                       "height": self.cfg.video.height,
                       "fps": self.cfg.video.fps},
            "microphone": {"index": self.cfg.audio.device_index,
                           "sample_rate": self.cfg.audio.sample_rate},
            "imu": {"mac": self.cfg.imu.mac_address,
                    "connected": self.imu.connected},
        }
        if self.session is not None:
            meta = self.session.finalize(devices=devices, durations=durations)
            self.session_label.setText(f"Session: saved → {meta.parent}")
            QMessageBox.information(
                self, "Session complete",
                f"Saved to:\n{meta.parent}\n\n"
                f"Frames: {durations['video_frames']}  |  "
                f"IMU samples: {durations['imu_samples']}\n\n"
                "Please return the IMU device to the charger."
            )
        self._recording = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.eye_blur_box.setEnabled(True)
        self.protocol.stop()
        self.cam_status.set_state("connected")
        self.mic_status.set_state("unknown")
        self.imu_status.set_state("unknown")

    def _tear_down(self, started: list[str]) -> None:
        # Reverse-order shutdown so producers stop before consumers.
        if "angles" in started and self.angles is not None:
            try:
                self.video.on_frame = None
                self.angles.stop()
            except Exception:
                pass
        if "audio" in started:
            try: self.audio.stop()
            except Exception: pass
        if "video" in started:
            try: self.video.stop()
            except Exception: pass
        if "imu" in started:
            try: self.imu.stop()
            except Exception: pass

    # ----------------------------------------------- periodic UI tick

    def _on_ui_tick(self) -> None:
        # Camera preview
        latest = self.video.latest_frame()
        if latest is not None:
            self.preview.show_frame(latest[0])
        elif not self._recording:
            # Best-effort: keep showing fresh preview frames before recording.
            f = self.video.grab_one()
            if f is not None:
                self.preview.show_frame(f)

        # Audio level
        self.audio_meter.set_level(self.audio.level())

        # IMU plot
        if self.imu.connected:
            ax, ay, az, *_ = self.imu.latest()
            self.imu_plot.push(ax, ay, az)

        # Protocol
        if self._recording:
            tick = self.protocol.update()
            self.prompt_label.setText(
                f"Brush: <b>{tick.label}</b>"
                f"<br><span style='font-size:14px;color:#bbb;'>"
                f"region {tick.region_index + 1} / {tick.region_total} — "
                f"{tick.seconds_remaining:0.1f}s left</span>"
            )
            in_region = self.cfg.protocol.seconds_per_region - tick.seconds_remaining
            self.region_progress.setValue(int(1000 * in_region / max(
                self.cfg.protocol.seconds_per_region, 1e-3)))
            total = self.protocol.total_seconds()
            self.session_progress.setValue(int(1000 * (total - tick.total_remaining)
                                                / max(total, 1e-3)))

            if tick.transitioned and self.session is not None and not tick.finished:
                self.session.begin_segment(tick.label)

            if tick.finished:
                self._on_stop()

    # ----------------------------------------------- cleanup

    def closeEvent(self, ev) -> None:  # noqa: N802 (Qt signature)
        if self._recording:
            self._on_stop()
        try:
            self.video.stop()
        except Exception:
            pass
        super().closeEvent(ev)
