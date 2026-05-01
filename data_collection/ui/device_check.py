"""Device-check page — verify each modality is producing live signal
before any data is written.

Three live panels, all auto-passing on signal so the participant doesn't
have to know what "passing" means:

  • Camera + ONNX hand pipeline
      Camera frame is shown live with the 21-pt skeleton and brush-yaw
      arrow drawn on top. Auto-passes once the hand pipeline detects
      the hand for HAND_DETECT_FRAMES frames in a row.

  • Microphone
      Live VU meter with peak hold. Auto-passes once peak crosses
      MIC_PEAK_THRESHOLD (a tap or a few words clears this easily).

  • IMU
      Live accel + gyro tri-axis plots and a roll/pitch/yaw readout.
      Auto-passes once we have at least IMU_MIN_SAMPLES samples and the
      motion energy has crossed IMU_ENERGY_THRESHOLD (a single wiggle
      clears it).

Continue gates on camera + mic. IMU is recommended-but-optional — if
the SDK isn't installed or the brush hasn't been wiggled yet, the
operator can still proceed and the rest of the modalities will record
fine.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from ..acquisition.angles import AnglesExtractor
from ..acquisition.audio import AudioRecorder
from ..acquisition.imu import ImuRecorder
from ..acquisition.video import VideoRecorder
from ..config import AppConfig
from ..utils.clock import now
from .widgets import (
    AudioMeter, IMUPlot, StatusLight, VideoPreview, make_card,
)


# Auto-pass thresholds — deliberately lenient. The point is to catch a
# dead device, not to reject a working one.
HAND_DETECT_FRAMES = 10        # ~0.5 s at 20 Hz UI tick
MIC_PEAK_THRESHOLD = 0.08      # quiet-room speech easily clears this
IMU_ENERGY_THRESHOLD = 0.15    # a single wiggle clears this
IMU_MIN_SAMPLES = 30


class DeviceCheckPage(QWidget):
    """Self-contained page; emits `ready` once Continue is clicked."""

    ready = pyqtSignal()
    cancelled = pyqtSignal()

    def __init__(
        self,
        cfg: AppConfig,
        video: VideoRecorder,
        audio: AudioRecorder,
        imu: ImuRecorder,
        angles: AnglesExtractor,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.video = video
        self.audio = audio
        self.imu = imu
        self.angles = angles

        self._cam_ok = False
        self._mic_ok = False
        self._imu_ok = False
        self._hand_streak = 0
        self._audio_probed = False
        self._meter_stream = None
        # We synthesize a frame index for the angles worker because the
        # video recorder isn't running its capture thread yet (we're in
        # preview mode). The worker uses this for palm-detection cadence
        # via `palm_every_n`.
        self._preview_frame_idx = 0

        self._build_ui()
        self._wire()

        # Bring the camera up immediately so the participant sees themselves
        # while reading the page.
        if not self.video.open_preview():
            self.cam_status.set_state("error")
        else:
            self.cam_status.set_state("connected")

        # Run the hand pipeline in preview mode so the overlay is live and
        # the ONNX models stay loaded for the labeled session.
        self._start_angles_preview()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)  # 20 Hz

    # -------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(12)

        title = QLabel("Quick device check")
        title.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #f0f0f0; "
            "background: transparent; border: none;"
        )
        outer.addWidget(title)

        sub = QLabel(
            "Each panel below lights up green automatically once it sees "
            "live signal. The Continue button enables when the camera and "
            "microphone are confirmed."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(
            "color: #aaaaaa; font-size: 13px; "
            "background: transparent; border: none;"
        )
        outer.addWidget(sub)

        body = QHBoxLayout()
        body.setSpacing(14)
        outer.addLayout(body, stretch=1)

        # ----- LEFT column: camera + ONNX overlay -----
        cam_card, cam_layout = make_card("Camera + hand tracking")
        cam_top = QHBoxLayout()
        self.cam_status = StatusLight("Camera")
        cam_top.addWidget(self.cam_status, stretch=1)
        self.cam_combo = QComboBox()
        self.cam_combo.setMinimumWidth(180)
        cam_top.addWidget(self.cam_combo)
        cam_layout.addLayout(cam_top)

        self.preview = VideoPreview()
        self.preview.setMinimumHeight(360)
        cam_layout.addWidget(self.preview, stretch=1)

        self.cam_hint = QLabel(
            "Hold your brushing hand in front of the camera. A blue "
            "skeleton + green arrow means the model is tracking."
        )
        self.cam_hint.setWordWrap(True)
        self.cam_hint.setStyleSheet(
            "color: #888888; font-size: 12px; "
            "background: transparent; border: none;"
        )
        cam_layout.addWidget(self.cam_hint)
        body.addWidget(cam_card, stretch=3)

        # ----- RIGHT column: mic + IMU stacked -----
        right = QVBoxLayout()
        right.setSpacing(14)
        body.addLayout(right, stretch=2)

        # Mic
        mic_card, mic_layout = make_card("Microphone")
        mic_top = QHBoxLayout()
        self.mic_status = StatusLight("Mic")
        mic_top.addWidget(self.mic_status, stretch=1)
        self.mic_combo = QComboBox()
        self.mic_combo.setMinimumWidth(180)
        mic_top.addWidget(self.mic_combo)
        mic_layout.addLayout(mic_top)
        self.audio_meter = AudioMeter()
        mic_layout.addWidget(self.audio_meter)
        self.mic_hint = QLabel("Tap the mic or say a few words. The bar should jump.")
        self.mic_hint.setWordWrap(True)
        self.mic_hint.setStyleSheet(
            "color: #888888; font-size: 12px; "
            "background: transparent; border: none;"
        )
        mic_layout.addWidget(self.mic_hint)
        right.addWidget(mic_card)

        # IMU
        imu_card, imu_layout = make_card("IMU (toothbrush)")
        imu_top = QHBoxLayout()
        self.imu_status = StatusLight("IMU")
        imu_top.addWidget(self.imu_status, stretch=1)
        self.btn_connect_imu = QPushButton("Connect")
        self.btn_connect_imu.setMinimumWidth(110)
        self.btn_connect_imu.setStyleSheet(
            "QPushButton { padding: 6px 14px; background: #1f1f1f; "
            "color: #ddd; border: 1px solid #333; border-radius: 4px; } "
            "QPushButton:hover { background: #2a2a2a; border-color: #4d8ff0; } "
            "QPushButton:disabled { color: #777; background: #161616; }"
        )
        imu_top.addWidget(self.btn_connect_imu)
        imu_layout.addLayout(imu_top)

        self.accel_plot = IMUPlot(
            title="Accel (g) — x red, y green, z blue",
            y_range=2.0, units="g",
        )
        self.gyro_plot = IMUPlot(
            title="Gyro (deg/s)",
            y_range=300.0, units="dps",
        )
        imu_layout.addWidget(self.accel_plot, stretch=1)
        imu_layout.addWidget(self.gyro_plot, stretch=1)

        self.orient_label = QLabel("orientation:  roll  —    pitch  —    yaw  —")
        self.orient_label.setStyleSheet(
            "color: #cccccc; font-size: 12px; font-family: monospace; "
            "background: transparent; border: none; padding: 4px 0;"
        )
        imu_layout.addWidget(self.orient_label)

        self.imu_hint = QLabel("Wiggle the toothbrush. Both lines should jump.")
        self.imu_hint.setWordWrap(True)
        self.imu_hint.setStyleSheet(
            "color: #888888; font-size: 12px; "
            "background: transparent; border: none;"
        )
        imu_layout.addWidget(self.imu_hint)
        right.addWidget(imu_card, stretch=1)

        # ----- footer -----
        footer = QHBoxLayout()
        self.summary = QLabel("")
        self.summary.setStyleSheet(
            "color: #aaaaaa; font-size: 13px; "
            "background: transparent; border: none;"
        )
        footer.addWidget(self.summary, stretch=1)

        self.btn_back = QPushButton("Cancel")
        self.btn_back.setStyleSheet(
            "QPushButton { padding: 10px 18px; background: #1f1f1f; "
            "color: #ccc; border: 1px solid #333; border-radius: 6px; }"
        )
        footer.addWidget(self.btn_back)

        self.btn_continue = QPushButton("Continue →")
        self.btn_continue.setEnabled(False)
        self.btn_continue.setStyleSheet(
            "QPushButton { font-size: 15px; font-weight: 600; "
            "  padding: 10px 22px; background: #2d6cdf; color: white; "
            "  border-radius: 6px; } "
            "QPushButton:disabled { background: #2a2a2a; color: #666; } "
            "QPushButton:hover:!disabled { background: #3a7cf0; }"
        )
        footer.addWidget(self.btn_continue)

        outer.addLayout(footer)

        self._populate_device_combos()

    def _wire(self) -> None:
        self.cam_combo.currentIndexChanged.connect(self._on_camera_selected)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_selected)
        self.btn_connect_imu.clicked.connect(self._on_connect_imu)
        self.btn_continue.clicked.connect(self._on_continue)
        self.btn_back.clicked.connect(self.cancelled.emit)

    # -------------------------------------------------- device enumeration

    def _populate_device_combos(self) -> None:
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        cams = self.video.list_devices()
        if not cams:
            self.cam_combo.addItem("(no cameras found)", -1)
            self.cam_combo.setEnabled(False)
        else:
            selected = 0
            for i, (idx, name) in enumerate(cams):
                self.cam_combo.addItem(f"{idx}: {name}", idx)
                if idx == self.cfg.video.device_index:
                    selected = i
            self.cam_combo.setCurrentIndex(selected)
        self.cam_combo.blockSignals(False)

        self.mic_combo.blockSignals(True)
        self.mic_combo.clear()
        self.mic_combo.addItem("Default", None)
        selected = 0
        for i, (idx, name) in enumerate(self.audio.list_devices(), start=1):
            self.mic_combo.addItem(f"{idx}: {name}", idx)
            if idx == self.cfg.audio.device_index:
                selected = i
        self.mic_combo.setCurrentIndex(selected)
        self.mic_combo.blockSignals(False)

    def _on_camera_selected(self, i: int) -> None:
        idx = self.cam_combo.itemData(i)
        if idx is None or idx < 0 or idx == self.cfg.video.device_index:
            return
        self.video.set_device(int(idx))
        self._cam_ok = False
        self._hand_streak = 0
        self.cam_status.set_state("connected")
        self._refresh_continue()

    def _on_mic_selected(self, i: int) -> None:
        idx = self.mic_combo.itemData(i)
        # Re-probe under the new device.
        self._close_meter_stream()
        self.audio.set_device(int(idx) if idx is not None else None)
        self._mic_ok = False
        self.mic_status.set_state("unknown")
        self.audio_meter.reset_peak()
        self._audio_probed = False
        self._refresh_continue()

    # -------------------------------------------------- IMU connect

    def _on_connect_imu(self) -> None:
        if not self.imu.available():
            self.imu_status.set_state("error")
            QMessageBox.warning(
                self, "IMU",
                "metawear SDK is not installed.\n\n"
                "Install with `pip install metawear` to enable IMU capture. "
                "Recording can still proceed without it."
            )
            return

        self.btn_connect_imu.setEnabled(False)
        self.btn_connect_imu.setText("Connecting…")
        # The metawear scan blocks; running it on the UI thread is fine
        # for an explicit button-press.
        try:
            self.imu.start()
            self.imu_status.set_state("connected")
            self.btn_connect_imu.setText("Connected")
        except Exception as e:
            self.imu_status.set_state("error")
            self.btn_connect_imu.setEnabled(True)
            self.btn_connect_imu.setText("Retry connect")
            QMessageBox.warning(self, "IMU connect failed", str(e))

    # -------------------------------------------------- preview-mode angles

    def _start_angles_preview(self) -> None:
        try:
            self.angles.start(write_csv=False)
        except Exception as e:
            # The overlay is nice-to-have — recording can still proceed
            # without it. Surface the failure in the camera hint so the
            # operator knows why no skeleton appears.
            self.cam_hint.setText(
                f"Hand-pose model failed to load — overlay disabled.\n({e})"
            )
            self.cam_hint.setStyleSheet(
                "color: #e08c44; font-size: 12px; "
                "background: transparent; border: none;"
            )
            return

        # NB: we cannot use `self.video.on_frame = self.angles.enqueue`
        # here. That hook only fires from VideoRecorder._loop (the
        # recording thread), which isn't running during the device check
        # — we're in preview mode and pulling frames via grab_one() in
        # _tick(). We push frames into the worker manually from _tick()
        # instead. The hook is wired up properly later by
        # LabeledSessionPage.begin_session().

    # -------------------------------------------------- audio probe (lazy)

    def _ensure_audio_running(self) -> None:
        """Open a lightweight input stream so the meter has data to show."""
        if self._audio_probed:
            return
        self._audio_probed = True
        try:
            self._open_meter_stream()
            self.mic_status.set_state("connected")
        except Exception as e:
            self.mic_status.set_state("error")
            self.audio.error = str(e)
            QMessageBox.warning(self, "Microphone", str(e))

    def _open_meter_stream(self) -> None:
        """Thin sounddevice stream just for the live meter.

        Don't reuse AudioRecorder.start() — that opens a WAV writer and
        we don't have a session folder yet. The meter only needs RMS,
        which we can feed back into the recorder's level field.
        """
        import sounddevice as sd
        if self._meter_stream is not None:
            return

        cfg = self.cfg.audio

        def cb(indata, frames, time_info, status):
            if status:
                return
            sample = indata[::4].astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(sample * sample) + 1e-12))
            level = min(1.0, rms * 4.0)
            with self.audio._level_lock:  # type: ignore[attr-defined]
                self.audio._level = 0.6 * self.audio._level + 0.4 * level

        self._meter_stream = sd.InputStream(
            device=cfg.device_index,
            samplerate=cfg.sample_rate,
            channels=cfg.channels,
            dtype=cfg.dtype,
            blocksize=cfg.blocksize,
            callback=cb,
        )
        self._meter_stream.start()

    def _close_meter_stream(self) -> None:
        s = self._meter_stream
        if s is None:
            return
        try:
            s.stop(); s.close()
        except Exception:
            pass
        self._meter_stream = None

    # -------------------------------------------------- per-tick

    def _tick(self) -> None:
        # ---- camera + ONNX overlay ----
        # No latest_frame() here — the recording thread isn't running
        # yet, so grab a fresh frame directly off the camera each tick.
        frame = self.video.grab_one()

        # Push the frame into the angles worker so it can run palm-
        # detection + landmarks. This is the device-check equivalent of
        # the on_frame hook the recording thread normally provides.
        if frame is not None and self.angles is not None:
            try:
                self.angles.enqueue(
                    frame.copy(), self._preview_frame_idx, now(),
                )
                self._preview_frame_idx += 1
            except Exception:
                pass  # never let an enqueue failure kill the UI tick

        landmarks = self.angles.latest_landmarks() if self.angles else None
        latest_angles = self.angles.latest() if self.angles else None
        if latest_angles is not None:
            wrist_pitch, wrist_roll, brush_yaw = latest_angles
        else:
            wrist_pitch = wrist_roll = brush_yaw = None

        if frame is not None:
            self.preview.show_frame(
                frame,
                landmarks=landmarks,
                brush_yaw_deg=brush_yaw,
                wrist_pitch_deg=wrist_pitch,
                wrist_roll_deg=wrist_roll,
            )

        if landmarks is not None:
            self._hand_streak += 1
            if self._hand_streak >= HAND_DETECT_FRAMES and not self._cam_ok:
                self._cam_ok = True
                self.cam_status.set_state("ok")
                self.cam_hint.setText(
                    "✓ Hand detected — the camera and the ONNX pipeline are working."
                )
                self.cam_hint.setStyleSheet(
                    "color: #3ad06b; font-size: 12px; "
                    "background: transparent; border: none;"
                )
        else:
            self._hand_streak = max(0, self._hand_streak - 1)

        # ---- mic ----
        self._ensure_audio_running()
        self.audio_meter.set_level(self.audio.level())
        if self.audio_meter.peak() >= MIC_PEAK_THRESHOLD and not self._mic_ok:
            self._mic_ok = True
            self.mic_status.set_state("ok")
            self.mic_hint.setText("✓ Microphone is picking up sound.")
            self.mic_hint.setStyleSheet(
                "color: #3ad06b; font-size: 12px; "
                "background: transparent; border: none;"
            )

        # ---- IMU ----
        if self.imu.connected:
            ax, ay, az, gx, gy, gz = self.imu.latest()
            self.accel_plot.push(ax, ay, az)
            self.gyro_plot.push(gx, gy, gz)
            roll, pitch, yaw = self.imu.orientation()
            self.orient_label.setText(
                f"orientation:  roll {roll:+6.1f}°    "
                f"pitch {pitch:+6.1f}°    yaw {yaw:+6.1f}°"
            )
            energy_ok = (self.accel_plot.energy() >= IMU_ENERGY_THRESHOLD
                         or self.gyro_plot.energy() >= IMU_ENERGY_THRESHOLD)
            samples_ok = self.imu.sample_count >= IMU_MIN_SAMPLES
            if energy_ok and samples_ok and not self._imu_ok:
                self._imu_ok = True
                self.imu_status.set_state("ok")
                self.imu_hint.setText("✓ IMU is streaming and registering motion.")
                self.imu_hint.setStyleSheet(
                    "color: #3ad06b; font-size: 12px; "
                    "background: transparent; border: none;"
                )

        self._refresh_continue()

    # -------------------------------------------------- gating

    def _refresh_continue(self) -> None:
        # Camera + mic are required. IMU is recommended but optional, so
        # the summary spells out exactly what the operator will give up
        # by clicking Continue without it.
        required_ok = self._cam_ok and self._mic_ok
        self.btn_continue.setEnabled(required_ok)
        if not self._cam_ok:
            msg = "Waiting for the camera to detect a hand…"
        elif not self._mic_ok:
            msg = "Waiting for sound on the microphone…"
        elif not self._imu_ok:
            msg = (
                "Camera and mic look good. IMU not yet verified — "
                "connect and wiggle, or continue without it."
            )
        else:
            msg = "✓ All three devices look good. Click Continue to start the session."
        self.summary.setText(msg)

    # -------------------------------------------------- forwarding

    def _on_continue(self) -> None:
        # Stop the preview-only audio stream — the recorder will open
        # its own (with the WAV writer) when the session starts.
        self._close_meter_stream()
        # Camera + angles keep running; the labeled-session page reuses them.
        self._timer.stop()
        self.ready.emit()

    def shutdown(self) -> None:
        self._timer.stop()
        self._close_meter_stream()
