"""Device-check page — verify each modality is producing live signal
before any data is written.

Three live panels, all auto-passing on signal:

  • Camera + ONNX hand pipeline — live preview with the 21-pt skeleton
    + brush-yaw arrow overlaid. Auto-passes after HAND_DETECT_FRAMES
    consecutive detections.
  • Microphone — live VU meter with peak hold. Auto-passes once peak
    crosses MIC_PEAK_THRESHOLD.
  • IMU — live accel + gyro tri-axis plots and a roll/pitch/yaw
    readout. Auto-passes once we have IMU_MIN_SAMPLES samples and the
    motion energy crosses IMU_ENERGY_THRESHOLD.

Continue gates on camera + mic. IMU is recommended-but-optional.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QVBoxLayout, QWidget,
)

from ..acquisition.angles import AnglesExtractor
from ..acquisition.audio import AudioRecorder
from ..acquisition.imu import ImuRecorder
from ..acquisition.video import VideoRecorder
from ..config import AppConfig
from ..utils.clock import now
from ..utils.device_cache import save_audio_name, save_video_name
from .theme import PRIMARY_BUTTON_QSS, SECONDARY_BUTTON_QSS
from .widgets import (
    PALETTE, AudioMeter, IMUPlot, Pose3DWidget, StatusLight, VideoPreview,
    make_card,
)


# Auto-pass thresholds — deliberately lenient. The point is to catch a
# dead device, not to reject a working one.
HAND_DETECT_FRAMES = 10
MIC_PEAK_THRESHOLD = 0.08
IMU_ENERGY_THRESHOLD = 0.15
IMU_MIN_SAMPLES = 30

# IMU connect retry cadence. The puck sleeps when idle and warble's
# connect timeout fires after ~10s, so we pause briefly between attempts
# to give the user time to wake the device with a button tap.
IMU_RETRY_DELAY_S = 2.0


class _ImuConnectWorker(QObject):
    """Main-thread IMU connect retry loop, driven by QTimer.singleShot.

    History: this was originally a QThread so the UI could stay live
    during warble's ~5 s blocking connect call. That turned out to
    crash with "buffer overflow detected" — warble's libblepp uses
    thread-local C++ state, and being called from a QThread (rather
    than the main pthread) corrupts that state when Qt has already
    initialized its own per-thread machinery. Bare metawear calls
    work fine on the main thread; same calls on a QThread blow up.
    See imu.py module docstring + the bare smoke test at
    /tmp/imu_min.py for the comparison.

    The trade-off of running on the main thread: the UI freezes for
    ~5 s during each imu.start() call. That's acceptable on the
    device-check screen where the user is already waiting for the
    puck to come up. Between attempts the event loop runs normally,
    so cancel via the Connect button is responsive.

    Public API mirrors the old QThread shape (start / cancel /
    isRunning / wait + the same signals) so the existing call sites
    in DeviceCheckPage don't need to change.
    """

    connected = pyqtSignal()
    attempt_failed = pyqtSignal(int, str)   # attempt number, error message
    aborted = pyqtSignal()
    finished = pyqtSignal()                 # mirrors QThread.finished

    def __init__(self, imu: ImuRecorder, parent=None) -> None:
        super().__init__(parent)
        self.imu = imu
        self._cancel = False
        self._attempt = 0
        self._running = False
        self._retry_timer: QTimer | None = None

    # ---- API compatible with the old QThread interface ----

    def start(self) -> None:
        self._running = True
        # Defer the first attempt by one event-loop tick so the caller's
        # post-start UI updates ("Connecting…") get painted before we
        # block the main thread inside imu.start().
        QTimer.singleShot(0, self._try_once)

    def cancel(self) -> None:
        self._cancel = True
        if self._retry_timer is not None:
            self._retry_timer.stop()
            self._retry_timer = None
        if not self._running:
            return
        # If cancelled between attempts, fire aborted+finished on the next
        # tick to match the old QThread sequencing.
        QTimer.singleShot(0, self._emit_aborted_if_idle)

    def isRunning(self) -> bool:
        return self._running

    def wait(self, _ms: int) -> bool:
        # No-op compatibility shim. Connect runs on the main thread, so by
        # the time shutdown() calls us either the call has returned or we
        # are inside it (in which case waiting from the same thread would
        # deadlock anyway).
        return True

    def deleteLater(self) -> None:
        # Match QObject's API; nothing extra to release.
        super().deleteLater()

    # ---- internals ----

    def _try_once(self) -> None:
        if self._cancel:
            self._emit_aborted_if_idle()
            return
        self._attempt += 1
        try:
            self.imu.start()
        except Exception as e:
            if self._cancel:
                self._emit_aborted_if_idle()
                return
            self.attempt_failed.emit(self._attempt, str(e))
            self._retry_timer = QTimer(self)
            self._retry_timer.setSingleShot(True)
            self._retry_timer.timeout.connect(self._try_once)
            self._retry_timer.start(int(IMU_RETRY_DELAY_S * 1000))
            return
        self._running = False
        self.connected.emit()
        self.finished.emit()

    def _emit_aborted_if_idle(self) -> None:
        if not self._running:
            return
        self._running = False
        self.aborted.emit()
        self.finished.emit()


class DeviceCheckPage(QWidget):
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
        self._imu_worker: _ImuConnectWorker | None = None
        # Frame index synthesised here because the video recorder's
        # capture thread isn't running during preview — see _tick.
        self._preview_frame_idx = 0

        self._build_ui()
        self._wire()

        if not self.video.open_preview():
            self.cam_status.set_state("error")
        else:
            self.cam_status.set_state("connected")

        self._start_angles_preview()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)  # 20 Hz

    # -------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 22, 24, 22)
        outer.setSpacing(14)

        title = QLabel("Quick device check")
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #1a1a1a;")
        outer.addWidget(title)

        sub = QLabel(
            "Each panel turns green automatically when it sees live "
            "signal. Continue enables once camera and microphone are confirmed."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {PALETTE['text_dim']}; font-size: 13px;")
        outer.addWidget(sub)

        body = QHBoxLayout()
        body.setSpacing(14)
        outer.addLayout(body, stretch=1)

        # ----- LEFT: camera + ONNX overlay -----
        cam_card, cam_layout = make_card("Camera + hand tracking")
        cam_top = QHBoxLayout()
        self.cam_status = StatusLight("Camera")
        cam_top.addWidget(self.cam_status, stretch=1)
        self.cam_combo = QComboBox()
        self.cam_combo.setMinimumWidth(180)
        cam_top.addWidget(self.cam_combo)
        self.btn_refresh_cam = QPushButton("↻ Refresh")
        self.btn_refresh_cam.setToolTip("Re-scan cameras after plugging or unplugging a device")
        self.btn_refresh_cam.setStyleSheet(SECONDARY_BUTTON_QSS)
        self.btn_refresh_cam.setMinimumWidth(96)
        cam_top.addWidget(self.btn_refresh_cam)
        cam_layout.addLayout(cam_top)

        self.preview = VideoPreview()
        self.preview.setMinimumHeight(380)
        cam_layout.addWidget(self.preview, stretch=1)

        self.cam_hint = QLabel(
            "Hold your brushing hand in front of the camera. "
            "A blue skeleton means the model is tracking."
        )
        self.cam_hint.setWordWrap(True)
        self.cam_hint.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px;"
        )
        cam_layout.addWidget(self.cam_hint)
        body.addWidget(cam_card, stretch=3)

        # ----- RIGHT: mic + IMU stacked -----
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
        self.btn_refresh_mic = QPushButton("↻ Refresh")
        self.btn_refresh_mic.setToolTip("Re-scan audio devices after plugging or unplugging a mic")
        self.btn_refresh_mic.setStyleSheet(SECONDARY_BUTTON_QSS)
        self.btn_refresh_mic.setMinimumWidth(96)
        mic_top.addWidget(self.btn_refresh_mic)
        mic_layout.addLayout(mic_top)
        self.audio_meter = AudioMeter()
        mic_layout.addWidget(self.audio_meter)
        self.mic_hint = QLabel("Tap the mic or say a few words.")
        self.mic_hint.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px;"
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
        imu_top.addWidget(self.btn_connect_imu)
        imu_layout.addLayout(imu_top)

        # 3D pose viewer is the primary IMU readout (matches what the
        # session writes to imu_quat.csv). Accel/gyro plots stay below
        # as a quick "is it streaming?" sanity check and to power the
        # auto-pass energy threshold.
        self.pose3d = Pose3DWidget()
        imu_layout.addWidget(self.pose3d, stretch=2)

        self.accel_plot = IMUPlot(
            title="Accel (g)  •  x red, y green, z blue",
            y_range=2.0, units="g",
        )
        self.gyro_plot = IMUPlot(
            title="Gyro (deg/s)",
            y_range=300.0, units="dps",
        )
        imu_layout.addWidget(self.accel_plot, stretch=1)
        imu_layout.addWidget(self.gyro_plot, stretch=1)

        self.imu_hint = QLabel("Wiggle the toothbrush — the lines should jump.")
        self.imu_hint.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px;"
        )
        imu_layout.addWidget(self.imu_hint)
        right.addWidget(imu_card, stretch=1)

        # ----- footer -----
        footer = QHBoxLayout()
        self.summary = QLabel("")
        self.summary.setStyleSheet(
            f"color: {PALETTE['text_dim']}; font-size: 13px;"
        )
        footer.addWidget(self.summary, stretch=1)

        self.btn_back = QPushButton("Cancel")
        self.btn_back.setStyleSheet(SECONDARY_BUTTON_QSS)
        footer.addWidget(self.btn_back)

        self.btn_continue = QPushButton("Continue →")
        self.btn_continue.setEnabled(False)
        self.btn_continue.setStyleSheet(PRIMARY_BUTTON_QSS)
        footer.addWidget(self.btn_continue)

        outer.addLayout(footer)

        self._populate_device_combos()

    def _wire(self) -> None:
        self.cam_combo.currentIndexChanged.connect(self._on_camera_selected)
        self.mic_combo.currentIndexChanged.connect(self._on_mic_selected)
        self.btn_refresh_cam.clicked.connect(self._on_refresh_cameras)
        self.btn_refresh_mic.clicked.connect(self._on_refresh_mics)
        self.btn_connect_imu.clicked.connect(self._on_connect_imu)
        self.btn_continue.clicked.connect(self._on_continue)
        self.btn_back.clicked.connect(self.cancelled.emit)

    # -------------------------------------------------- device enumeration

    def _populate_device_combos(self) -> None:
        # Combo items carry a (idx, name) tuple as their data so we can
        # persist by name (stable across replug) but still know the live
        # numeric index for opening the device right now.
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        cams = self.video.list_devices()
        if not cams:
            self.cam_combo.addItem("(no cameras found)", (-1, ""))
            self.cam_combo.setEnabled(False)
        else:
            self.cam_combo.setEnabled(True)
            selected = self._best_match_row(
                cams, self.cfg.video.device_name, self.cfg.video.device_index,
            )
            for idx, name in cams:
                self.cam_combo.addItem(f"{idx}: {name}", (idx, name))
            self.cam_combo.setCurrentIndex(selected)
        self.cam_combo.blockSignals(False)

        self.mic_combo.blockSignals(True)
        self.mic_combo.clear()
        # Sentinel "Default" → (None, "") means "PortAudio default".
        self.mic_combo.addItem("Default", (None, ""))
        mics = self.audio.list_devices()
        selected = 0
        if self.cfg.audio.device_name or self.cfg.audio.device_index is not None:
            row = self._best_match_row(
                mics, self.cfg.audio.device_name, self.cfg.audio.device_index,
            )
            # +1 to skip the Default sentinel; -1 sentinel from helper means
            # no match, fall back to Default.
            selected = row + 1 if row >= 0 else 0
        for idx, name in mics:
            self.mic_combo.addItem(f"{idx}: {name}", (idx, name))
        self.mic_combo.setCurrentIndex(selected)
        self.mic_combo.blockSignals(False)

    @staticmethod
    def _best_match_row(
        devices: list[tuple[int, str]],
        want_name: str | None,
        want_index: int | None,
    ) -> int:
        """Return the row index in `devices` that best matches the saved
        selection. Name-substring (case-insensitive) wins; numeric index
        is the fallback. Returns -1 if no match — caller handles default.
        """
        if want_name:
            needle = want_name.lower()
            for i, (_idx, n) in enumerate(devices):
                if needle in n.lower():
                    return i
        if want_index is not None:
            for i, (idx, _n) in enumerate(devices):
                if idx == want_index:
                    return i
        return -1 if devices else 0

    def _on_camera_selected(self, i: int) -> None:
        data = self.cam_combo.itemData(i)
        if not data:
            return
        idx, name = data
        if idx is None or idx < 0:
            return
        # Pin by name so a later replug re-resolves correctly. set_device_name
        # reopens the preview itself.
        self.cfg.video.device_index = int(idx)
        self.video.set_device_name(name or None)
        save_video_name(name or None)
        self._cam_ok = False
        self._hand_streak = 0
        self.cam_status.set_state("connected")
        self._refresh_continue()

    def _on_mic_selected(self, i: int) -> None:
        data = self.mic_combo.itemData(i)
        if not data:
            return
        idx, name = data
        self._close_meter_stream()
        # Index is the fallback if the named device disappears later.
        self.cfg.audio.device_index = int(idx) if idx is not None else None
        self.audio.set_device_name(name or None)
        save_audio_name(name or None)
        self._mic_ok = False
        self.mic_status.set_state("unknown")
        self.audio_meter.reset_peak()
        self._audio_probed = False
        self._refresh_continue()

    # -------------------------------------------------- refresh

    def _on_refresh_cameras(self) -> None:
        """Re-scan cameras and rebuild the dropdown.

        Selection is restored by name if the previously-picked device is
        still present. Otherwise the first available camera is selected.
        """
        cams = self.video.list_devices()
        self._populate_device_combos()
        sel_label = "(none)"
        if self.cam_combo.isEnabled():
            data = self.cam_combo.itemData(self.cam_combo.currentIndex())
            if data and data[0] is not None and data[0] >= 0:
                idx, name = data
                self.cfg.video.device_index = int(idx)
                self.video.set_device_name(name or None)
                sel_label = f"{idx}: {name}"
        self._cam_ok = False
        self._hand_streak = 0
        self.cam_status.set_state("connected")
        self.cam_hint.setText(
            f"↻ Re-scanned — found {len(cams)} camera(s). Now using: {sel_label}"
        )
        self.cam_hint.setStyleSheet(
            f"color: {PALETTE['success']}; font-size: 12px;"
        )
        self._refresh_continue()

    def _on_refresh_mics(self) -> None:
        """Re-scan audio inputs and rebuild the dropdown."""
        self._close_meter_stream()
        # PortAudio caches its device list — reload it so newly-plugged
        # USB mics actually appear.
        try:
            import sounddevice as sd
            sd._terminate()
            sd._initialize()
        except Exception:
            pass
        mics = self.audio.list_devices()
        self._populate_device_combos()
        sel_label = "Default"
        data = self.mic_combo.itemData(self.mic_combo.currentIndex())
        if data:
            idx, name = data
            self.cfg.audio.device_index = int(idx) if idx is not None else None
            self.audio.set_device_name(name or None)
            sel_label = f"{idx}: {name}" if idx is not None else "Default"
        self._mic_ok = False
        self.mic_status.set_state("unknown")
        self.audio_meter.reset_peak()
        self._audio_probed = False
        self.mic_hint.setText(
            f"↻ Re-scanned — found {len(mics)} mic(s). Now using: {sel_label}"
        )
        self.mic_hint.setStyleSheet(
            f"color: {PALETTE['success']}; font-size: 12px;"
        )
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
        # Already busy → second click cancels the retry loop.
        if self._imu_worker is not None and self._imu_worker.isRunning():
            self._imu_worker.cancel()
            self.btn_connect_imu.setEnabled(False)
            self.btn_connect_imu.setText("Cancelling…")
            return
        # Already connected → ignore.
        if self.imu.connected:
            return

        self.btn_connect_imu.setText("Connecting… (cancel)")
        self.imu_status.set_state("connecting")
        self.imu_hint.setText(
            "Searching for the MetaMotion puck — tap the button on the device "
            "to wake it. Will keep retrying until it connects."
        )
        self.imu_hint.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px;"
        )

        worker = _ImuConnectWorker(self.imu, self)
        worker.connected.connect(self._on_imu_connected)
        worker.attempt_failed.connect(self._on_imu_attempt_failed)
        worker.aborted.connect(self._on_imu_aborted)
        worker.finished.connect(self._clear_imu_worker)
        self._imu_worker = worker
        worker.start()

    def _on_imu_connected(self) -> None:
        self.imu_status.set_state("connected")
        self.btn_connect_imu.setEnabled(False)
        self.btn_connect_imu.setText("Connected")
        self.imu_hint.setText("Wiggle the toothbrush — the lines should jump.")
        self.imu_hint.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px;"
        )

    def _on_imu_attempt_failed(self, attempt: int, error: str) -> None:
        self.imu_status.set_state("connecting")
        self.btn_connect_imu.setText(f"Retrying… attempt {attempt + 1} (cancel)")
        self.imu_hint.setText(
            f"Attempt {attempt} failed: {error}\n"
            "Tap the puck button to wake it; retrying automatically."
        )
        self.imu_hint.setStyleSheet(
            f"color: {PALETTE['warning']}; font-size: 12px;"
        )

    def _on_imu_aborted(self) -> None:
        self.imu_status.set_state("error")
        self.btn_connect_imu.setEnabled(True)
        self.btn_connect_imu.setText("Connect")
        self.imu_hint.setText("Connection cancelled. You can retry or continue without IMU.")
        self.imu_hint.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px;"
        )

    def _clear_imu_worker(self) -> None:
        # finished fires after either connected or aborted; just drop the
        # ref so a future click can spawn a fresh worker.
        if self._imu_worker is not None:
            self._imu_worker.deleteLater()
            self._imu_worker = None
        self.btn_connect_imu.setEnabled(not self.imu.connected)

    # -------------------------------------------------- preview-mode angles

    def _start_angles_preview(self) -> None:
        try:
            self.angles.start(write_csv=False)
        except Exception as e:
            self.cam_hint.setText(
                f"Hand-pose model failed to load — overlay disabled.\n({e})"
            )
            self.cam_hint.setStyleSheet(
                f"color: {PALETTE['warning']}; font-size: 12px;"
            )
        # NB: the on_frame hook only fires from VideoRecorder._loop (the
        # recording thread), which isn't running yet. We push frames into
        # the worker manually from _tick(); LabeledSessionPage wires up
        # the proper hook later when recording starts.

    # -------------------------------------------------- audio probe (lazy)

    def _ensure_audio_running(self) -> None:
        if self._audio_probed:
            return
        self._audio_probed = True
        try:
            self._open_meter_stream()
            self.mic_status.set_state("connected")
            self.mic_hint.setText(
                f"Listening at {self.cfg.audio.sample_rate} Hz — tap the mic or say a few words."
            )
            self.mic_hint.setStyleSheet(
                f"color: {PALETTE['text_mute']}; font-size: 12px;"
            )
        except Exception as e:
            self.mic_status.set_state("error")
            self.audio.error = str(e)
            self.mic_hint.setText(
                f"Mic open failed: {e}\nTry a different device or click ↻ Refresh."
            )
            self.mic_hint.setStyleSheet(
                f"color: {PALETTE['warning']}; font-size: 12px;"
            )

    def _open_meter_stream(self) -> None:
        """Thin sounddevice stream just for the live meter.

        Don't reuse AudioRecorder.start() — that opens a WAV writer and
        we don't have a session folder yet. The meter only needs RMS,
        which we feed back into the recorder's level field.
        """
        import sounddevice as sd
        if self._meter_stream is not None:
            return

        cfg = self.cfg.audio

        def cb(indata, frames, time_info, status):
            if status:
                return
            g = float(cfg.digital_gain)
            sample = indata[::4].astype(np.float32) / 32768.0 * g
            np.clip(sample, -1.0, 1.0, out=sample)
            rms = float(np.sqrt(np.mean(sample * sample) + 1e-12))
            level = min(1.0, rms * 4.0)
            with self.audio._level_lock:  # type: ignore[attr-defined]
                self.audio._level = 0.6 * self.audio._level + 0.4 * level

        # Negotiate the sample rate first — Jieli wireless mic is 48k-only,
        # the laptop's DMIC16kHz is 16k-only. Whatever cfg says, this picks
        # a rate the device actually accepts and updates cfg in place so
        # the recorder agrees with the WAV writer later.
        rate = self.audio.negotiate_samplerate()

        self._meter_stream = sd.InputStream(
            device=self.audio.resolved_device_index(),
            samplerate=rate,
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
        frame = self.video.grab_one()

        if frame is not None and self.angles is not None:
            try:
                self.angles.enqueue(
                    frame.copy(), self._preview_frame_idx, now(),
                )
                self._preview_frame_idx += 1
            except Exception:
                pass  # never let an enqueue failure kill the UI tick

        landmarks = self.angles.latest_landmarks() if self.angles else {}
        latest_angles = self.angles.latest() if self.angles else None
        if latest_angles is not None:
            wrist_pitch, wrist_roll = latest_angles
        else:
            wrist_pitch = wrist_roll = None

        if frame is not None:
            self.preview.show_frame(
                frame,
                landmarks=landmarks,
                wrist_pitch_deg=wrist_pitch,
                wrist_roll_deg=wrist_roll,
            )

        if landmarks:
            self._hand_streak += 1
            if self._hand_streak >= HAND_DETECT_FRAMES and not self._cam_ok:
                self._cam_ok = True
                self.cam_status.set_state("ok")
                self.cam_hint.setText("✓ Hand detected — camera and ONNX pipeline are working.")
                self.cam_hint.setStyleSheet(
                    f"color: {PALETTE['success']}; font-size: 12px;"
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
                f"color: {PALETTE['success']}; font-size: 12px;"
            )

        # ---- IMU ----
        if self.imu.connected:
            ax, ay, az, gx, gy, gz = self.imu.latest()
            self.accel_plot.push(ax, ay, az)
            self.gyro_plot.push(gx, gy, gz)
            qw, qx, qy, qz = self.imu.quaternion()
            self.pose3d.set_quaternion(
                qw, qx, qy, qz,
                calibration=self.imu.calibration_accuracy(),
            )
            energy_ok = (self.accel_plot.energy() >= IMU_ENERGY_THRESHOLD
                         or self.gyro_plot.energy() >= IMU_ENERGY_THRESHOLD)
            samples_ok = self.imu.sample_count >= IMU_MIN_SAMPLES
            if energy_ok and samples_ok and not self._imu_ok:
                self._imu_ok = True
                self.imu_status.set_state("ok")
                self.imu_hint.setText("✓ IMU is streaming and registering motion.")
                self.imu_hint.setStyleSheet(
                    f"color: {PALETTE['success']}; font-size: 12px;"
                )

        self._refresh_continue()

    # -------------------------------------------------- gating

    def _refresh_continue(self) -> None:
        required_ok = self._cam_ok and self._mic_ok
        self.btn_continue.setEnabled(required_ok)
        if not self._cam_ok:
            msg = "Waiting for the camera to detect a hand…"
        elif not self._mic_ok:
            msg = "Waiting for sound on the microphone…"
        elif not self._imu_ok:
            msg = ("Camera and mic look good. IMU not yet verified — "
                   "connect and wiggle, or continue without it.")
        else:
            msg = "✓ All three devices look good. Click Continue to start."
        self.summary.setText(msg)

    # -------------------------------------------------- forwarding

    def _on_continue(self) -> None:
        self._close_meter_stream()
        self._timer.stop()
        self.ready.emit()

    def shutdown(self) -> None:
        self._timer.stop()
        self._close_meter_stream()
        worker = self._imu_worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            # Bounded wait — warble's connect can sit blocked for ~10s
            # so don't hang the UI shutdown forever if it's mid-attempt.
            worker.wait(2000)
