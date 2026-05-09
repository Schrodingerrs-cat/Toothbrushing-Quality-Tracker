"""Labeled brushing-collection page.

Two visual states inside this page:

  IDLE      — 2×2 grid of large quadrant tiles + small live preview +
              "Finish session" button. Functions as both the picker
              and the pause-between-sectors screen.

  BRUSHING  — large flashing prompt + big countdown + live camera
              preview WITH ONNX overlay + live audio meter + live
              accel/gyro plots + roll/pitch/yaw readout. Same widgets
              as the device-check page, so the participant can confirm
              every modality is recording. 3-2-1 lead-in lets them get
              the brush in position.

All four modalities record continuously from when this page opens
until Finish. Tagged brushing windows are written to segments.csv with
the canonical quadrant key.
"""

from __future__ import annotations

import random
from typing import Optional

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy,
    QStackedWidget, QVBoxLayout, QWidget,
)

from ..acquisition.angles import AnglesExtractor
from ..acquisition.audio import AudioRecorder
from ..acquisition.imu import ImuRecorder
from ..acquisition.video import VideoRecorder
from ..config import AppConfig, QUADRANTS
from ..storage.session import Session
from ..utils.clock import monotonic_now
from .consent_dialog import ConsentResult
from .theme import DANGER_BUTTON_QSS, PRIMARY_BUTTON_QSS
from .widgets import (
    PALETTE, AudioMeter, BigPrompt, IMUPlot, QuadrantTile, VideoPreview,
    make_card,
)


# Grid slot coordinates for a 2×2 tile layout. The mapping from
# quadrant key -> slot is randomized per session (see
# `_random_tile_layout`) so a participant's habitual click pattern
# (e.g., always upper-left first) cannot leak into the labels via any
# slowly-drifting feature. The chosen mapping is recorded in
# metadata.json so post-hoc analysis can audit position bias.
_GRID_SLOTS: tuple[tuple[int, int], ...] = (
    (0, 0), (0, 1), (1, 0), (1, 1),
)


def _random_tile_layout() -> dict[str, tuple[int, int]]:
    keys = [k for k, _ in QUADRANTS]
    slots = list(_GRID_SLOTS)
    random.shuffle(slots)
    return dict(zip(keys, slots))


class LabeledSessionPage(QWidget):
    """Quadrant-driven labeled-collection page. Owns the Session lifecycle."""

    finished = pyqtSignal()  # emitted after Finish + metadata flush

    def __init__(
        self,
        cfg: AppConfig,
        consent: ConsentResult,
        video: VideoRecorder,
        audio: AudioRecorder,
        imu: ImuRecorder,
        angles: AnglesExtractor,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.consent = consent
        self.video = video
        self.audio = audio
        self.imu = imu
        self.angles = angles

        self.session: Optional[Session] = None
        self._recording = False
        self._brushing_key: Optional[str] = None
        self._brushing_label: Optional[str] = None
        self._countdown_left = 0
        self._window_started_mono: Optional[float] = None
        self._tiles: dict[str, QuadrantTile] = {}
        self._tile_layout: dict[str, tuple[int, int]] = _random_tile_layout()

        self._build_ui()
        self._wire()

        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._tick_timer.start(50)

        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(1000)
        self._countdown_timer.timeout.connect(self._countdown_step)

    # -------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 22, 24, 22)
        outer.setSpacing(12)

        # Header — recording indicator + session id
        head = QHBoxLayout()
        title = QLabel("Recording")
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #1a1a1a;")
        head.addWidget(title)
        self._rec_dot = QLabel("●")
        self._rec_dot.setStyleSheet(
            f"color: {PALETTE['error']}; font-size: 22px; padding-left: 6px;"
        )
        head.addWidget(self._rec_dot)
        head.addStretch(1)
        self.session_label = QLabel("starting…")
        self.session_label.setStyleSheet(
            f"color: {PALETTE['text_dim']}; font-size: 13px;"
        )
        head.addWidget(self.session_label)
        outer.addLayout(head)

        sub = QLabel(
            f"Tap a quadrant below, then brush it for "
            f"{int(self.cfg.protocol.seconds_per_region)} seconds. "
            "You can repeat any quadrant; the order is up to you. "
            "Tile positions are shuffled each session — read the labels."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {PALETTE['text_dim']}; font-size: 13px;")
        outer.addWidget(sub)

        # Body — two-page stack: idle picker / active brushing window
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, stretch=1)
        self.idle_page = self._build_idle_page()
        self.brushing_page = self._build_brushing_page()
        self.stack.addWidget(self.idle_page)
        self.stack.addWidget(self.brushing_page)

        # Footer
        footer = QHBoxLayout()
        self.devices_label = QLabel("")
        self.devices_label.setStyleSheet(
            f"color: {PALETTE['text_mute']}; font-size: 12px; "
            "font-family: monospace;"
        )
        footer.addWidget(self.devices_label, stretch=1)

        self.btn_done = QPushButton("Finish session")
        self.btn_done.setStyleSheet(PRIMARY_BUTTON_QSS)
        footer.addWidget(self.btn_done)
        outer.addLayout(footer)

    def _build_idle_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setSpacing(16)

        # LEFT: 2×2 quadrant grid
        tiles_widget = QWidget()
        grid = QGridLayout(tiles_widget)
        grid.setSpacing(14)
        for key, label in QUADRANTS:
            tile = QuadrantTile(key, label)
            tile.set_target(self.cfg.protocol.seconds_per_region)
            tile.chosen.connect(self._on_quadrant_chosen)
            self._tiles[key] = tile
            r, c = self._tile_layout[key]
            grid.addWidget(tile, r, c)
        lay.addWidget(tiles_widget, stretch=3)

        # RIGHT: small live preview + tip
        right_card, right_layout = make_card("Live camera")
        self.idle_preview = VideoPreview()
        self.idle_preview.setMinimumSize(280, 210)
        self.idle_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self.idle_preview, stretch=1)

        tip = QLabel(
            "Tip: stay roughly centred so the camera can see your hand "
            "the whole time."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {PALETTE['text_mute']}; font-size: 12px;")
        right_layout.addWidget(tip)
        lay.addWidget(right_card, stretch=2)

        return page

    def _build_brushing_page(self) -> QWidget:
        """Active-brushing layout: large camera + IMU + audio + big timer.

        The participant's eye lands on the big prompt + countdown at the
        top; the live signals on the right confirm at a glance that
        everything is still recording without distracting from the
        brushing task itself.
        """
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setSpacing(10)

        # ----- top strip: prompt + countdown -----
        prompt_strip = QHBoxLayout()
        prompt_strip.setSpacing(20)
        self.big_prompt = BigPrompt()
        self.big_prompt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        prompt_strip.addWidget(self.big_prompt, stretch=4)

        self.timer_label = QLabel("")
        self.timer_label.setAlignment(Qt.AlignCenter)
        self.timer_label.setStyleSheet(
            "font-size: 64px; font-weight: 800; color: #1a1a1a; "
            "padding: 0 20px;"
        )
        self.timer_label.setMinimumWidth(160)
        prompt_strip.addWidget(self.timer_label, stretch=1)
        lay.addLayout(prompt_strip)

        # ----- main body: camera (large) + live signals sidebar -----
        body = QHBoxLayout()
        body.setSpacing(14)

        cam_card, cam_layout = make_card("")
        cam_layout.setContentsMargins(8, 8, 8, 8)
        self.brushing_preview = VideoPreview()
        self.brushing_preview.setMinimumSize(640, 480)
        self.brushing_preview.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        cam_layout.addWidget(self.brushing_preview, stretch=1)
        body.addWidget(cam_card, stretch=5)

        # Sidebar — same widgets as the device-check page
        side = QVBoxLayout()
        side.setSpacing(12)

        mic_card, mic_layout = make_card("Microphone")
        self.brush_audio_meter = AudioMeter()
        mic_layout.addWidget(self.brush_audio_meter)
        side.addWidget(mic_card)

        imu_card, imu_layout = make_card("IMU")
        self.brush_accel_plot = IMUPlot(
            title="Accel (g)", y_range=2.0, units="g",
        )
        self.brush_gyro_plot = IMUPlot(
            title="Gyro (deg/s)", y_range=300.0, units="dps",
        )
        imu_layout.addWidget(self.brush_accel_plot, stretch=1)
        imu_layout.addWidget(self.brush_gyro_plot, stretch=1)
        self.brush_orient_label = QLabel(
            "orientation: roll —  pitch —  yaw —"
        )
        self.brush_orient_label.setStyleSheet(
            f"color: {PALETTE['text_dim']}; font-size: 12px; "
            "font-family: monospace; padding: 4px 0;"
        )
        imu_layout.addWidget(self.brush_orient_label)
        side.addWidget(imu_card, stretch=1)

        side_widget = QWidget()
        side_widget.setLayout(side)
        body.addWidget(side_widget, stretch=2)

        lay.addLayout(body, stretch=1)

        # ----- bottom: stop-early escape hatch -----
        # Anchored bottom-right with a guiding label on the left so the
        # button doesn't float in dead space. Outlined-red style draws the
        # eye for a deliberate "exit" action without competing with the
        # primary brushing prompt.
        controls = QHBoxLayout()
        controls.setContentsMargins(8, 8, 8, 4)
        self.stop_hint = QLabel(
            "Done early or need to retry this quadrant?"
        )
        self.stop_hint.setStyleSheet(
            f"color: {PALETTE['text_dim']}; font-size: 13px;"
        )
        controls.addWidget(self.stop_hint)
        controls.addStretch(1)
        self.btn_stop_window = QPushButton("End this quadrant ✕")
        self.btn_stop_window.setStyleSheet(DANGER_BUTTON_QSS)
        self.btn_stop_window.setMinimumWidth(200)
        self.btn_stop_window.setMinimumHeight(44)
        controls.addWidget(self.btn_stop_window)
        lay.addLayout(controls)

        return page

    def _wire(self) -> None:
        self.btn_done.clicked.connect(self._on_done)
        self.btn_stop_window.clicked.connect(self._on_stop_window)

    # ------------------------------------------------------- public

    def begin_session(self) -> bool:
        try:
            self.session = Session.create(
                cfg=self.cfg,
                participant_id=self.consent.participant_id,
                eye_blur=self.consent.eye_blur,
                consent_text=self.consent.consent_text,
            )
        except Exception as e:
            QMessageBox.critical(self, "Session create failed", str(e))
            return False

        self.session.tile_layout = dict(self._tile_layout)

        out = self.session.root
        self.video.out_dir = out
        self.audio.out_dir = out
        self.imu.out_dir = out
        self.angles.set_out_dir(out)

        started: list[str] = []
        try:
            self.video.start();  started.append("video")
            self.audio.start();  started.append("audio")
        except Exception as e:
            QMessageBox.critical(self, "Start failed", str(e))
            self._tear_down(started)
            return False

        # Angles is already running in preview mode — switch to write
        # mode without reloading the ONNX models.
        try:
            self.angles.begin_recording()
            self.video.on_frame = self.angles.enqueue
            started.append("angles")
        except Exception as e:
            QMessageBox.warning(
                self, "Hand-pose pipeline",
                f"Angles will not be recorded: {e}\n\n"
                "Video, audio, and IMU will still be captured."
            )

        if self.imu.available() and not self.imu.connected:
            try:
                self.imu.start()
                started.append("imu")
            except Exception as e:
                QMessageBox.warning(
                    self, "IMU",
                    f"IMU not started: {e}\n\nContinuing without it."
                )

        self._recording = True
        self.session_label.setText(f"session: {self.session.root.name}")
        return True

    # ------------------------------------------------------- flow

    def _on_quadrant_chosen(self, key: str) -> None:
        if not self._recording or self._brushing_key is not None:
            return
        label = next((lab for k, lab in QUADRANTS if k == key), key)
        self._brushing_key = key
        self._brushing_label = label
        self._countdown_left = max(1, self.cfg.protocol.countdown_seconds)
        self.stack.setCurrentWidget(self.brushing_page)
        self.big_prompt.show_message(
            f"Get ready —\nbrush  {label.upper()}",
            color=PALETTE["warning"],
            pulsing=True,
        )
        self.timer_label.setText(str(self._countdown_left))
        self._countdown_timer.start()

    def _countdown_step(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self.timer_label.setText(str(self._countdown_left))
            return
        self._countdown_timer.stop()
        self._begin_brushing_window()

    def _begin_brushing_window(self) -> None:
        assert self._brushing_key is not None
        self._window_started_mono = monotonic_now()
        self.big_prompt.show_message(
            f"BRUSH  {(self._brushing_label or '').upper()}",
            color=PALETTE["success"],
            pulsing=True,
        )
        if self.session is not None:
            self.session.begin_segment(self._brushing_key)

    def _end_brushing_window(self, completed: bool) -> None:
        if self._brushing_key is None:
            return
        elapsed = 0.0
        if self._window_started_mono is not None:
            elapsed = monotonic_now() - self._window_started_mono
            elapsed = min(elapsed, self.cfg.protocol.seconds_per_region)
        if self.session is not None:
            self.session.end_segment()
        tile = self._tiles.get(self._brushing_key)
        if tile is not None and elapsed > 0:
            tile.add_seconds(elapsed)

        self._brushing_key = None
        self._brushing_label = None
        self._window_started_mono = None
        self.big_prompt.stop_pulse()
        self.stack.setCurrentWidget(self.idle_page)

        if completed and all(t.is_done() for t in self._tiles.values()):
            self.session_label.setText(
                f"session: {self.session.root.name if self.session else ''}  "
                f"•  all 4 quadrants done — click Finish to save"
            )

    def _on_stop_window(self) -> None:
        if self._brushing_key is None:
            return
        # Aborting during the lead-in: no segment was opened yet.
        if self._countdown_timer.isActive():
            self._countdown_timer.stop()
            self._brushing_key = None
            self._brushing_label = None
            self.big_prompt.stop_pulse()
            self.stack.setCurrentWidget(self.idle_page)
            return
        self._end_brushing_window(completed=False)

    # ------------------------------------------------------- finish

    def _on_done(self) -> None:
        if self._brushing_key is not None:
            ans = QMessageBox.question(
                self, "Finish session",
                "A brushing window is still active. Stop it and finish?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            self._countdown_timer.stop()
            self._end_brushing_window(completed=False)

        self._tear_down(["angles", "audio", "video", "imu"])

        if self.session is not None:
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
                        "connected": self.imu.connected,
                        "sample_count": self.imu.sample_count,
                        "last_sample_t": self.imu.last_sample_t},
            }
            meta = self.session.finalize(devices=devices, durations=durations)
            covered = sum(1 for t in self._tiles.values() if t.is_done())
            QMessageBox.information(
                self, "Session complete",
                f"Saved to:\n{meta.parent}\n\n"
                f"Quadrants completed: {covered} / {len(self._tiles)}\n"
                f"Frames: {durations['video_frames']}  |  "
                f"IMU samples: {durations['imu_samples']}\n\n"
                "Please return the IMU device to the charger."
            )
        self._recording = False
        self.finished.emit()

    def _tear_down(self, started: list[str]) -> None:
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

    # ------------------------------------------------------- tick

    def _tick(self) -> None:
        # Live preview — paint into whichever stack page is visible.
        latest = self.video.latest_frame()
        frame = latest[0] if latest is not None else self.video.grab_one()
        landmarks = self.angles.latest_landmarks() if self.angles else None
        latest_angles = self.angles.latest() if self.angles else None
        if latest_angles is not None:
            wrist_pitch, wrist_roll, brush_yaw = latest_angles
        else:
            wrist_pitch = wrist_roll = brush_yaw = None

        if frame is not None:
            target = (self.brushing_preview
                      if self.stack.currentWidget() is self.brushing_page
                      else self.idle_preview)
            target.show_frame(
                frame,
                landmarks=landmarks,
                brush_yaw_deg=brush_yaw,
                wrist_pitch_deg=wrist_pitch,
                wrist_roll_deg=wrist_roll,
            )

        # Live audio + IMU on the brushing page only — confirms each
        # modality is recording without distracting on the picker page.
        on_brushing_page = self.stack.currentWidget() is self.brushing_page
        if on_brushing_page:
            self.brush_audio_meter.set_level(self.audio.level())
            if self.imu.connected:
                ax, ay, az, gx, gy, gz = self.imu.latest()
                self.brush_accel_plot.push(ax, ay, az)
                self.brush_gyro_plot.push(gx, gy, gz)
                roll, pitch, yaw = self.imu.orientation()
                self.brush_orient_label.setText(
                    f"orientation:  roll {roll:+6.1f}°    "
                    f"pitch {pitch:+6.1f}°    yaw {yaw:+6.1f}°"
                )

        # Brushing-window timer
        if self._window_started_mono is not None and not self._countdown_timer.isActive():
            elapsed = monotonic_now() - self._window_started_mono
            remaining = self.cfg.protocol.seconds_per_region - elapsed
            if remaining <= 0:
                self.timer_label.setText("0")
                self._end_brushing_window(completed=True)
            else:
                # +1 so we show "20" → "1" rather than "19" → "0"
                self.timer_label.setText(f"{int(remaining) + 1}")

        # Footer
        imu_state = "connected" if self.imu.connected else "off"
        if self.imu.connected:
            roll, pitch, yaw = self.imu.orientation()
            imu_orient = f" rpy={roll:+5.0f}/{pitch:+5.0f}/{yaw:+5.0f}°"
        else:
            imu_orient = ""
        self.devices_label.setText(
            f"video {self.video.frames_written:5d} fr   "
            f"audio {'on' if self._recording else 'off'}   "
            f"imu {imu_state}{imu_orient} ({self.imu.sample_count})   "
            f"angles {self.angles.frames_processed if self.angles else 0}"
        )

    # ------------------------------------------------------- shutdown

    def shutdown(self) -> None:
        self._tick_timer.stop()
        self._countdown_timer.stop()
        if self._recording:
            self._tear_down(["angles", "audio", "video", "imu"])
            self._recording = False
