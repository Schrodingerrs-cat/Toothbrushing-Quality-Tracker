"""Labeled brushing-collection page.

Visual states inside this page:

  IDLE       — tile grid + small live preview + "Finish session" button.
               Two grid contents:
                 * QUADRANTS phase — 2×2 of brushing-quadrant tiles.
                 * ACTIVITIES phase — 1×3 of negative-activity tiles
                   (drinking water, washing face, combing hair). The
                   page auto-progresses to this phase once all four
                   quadrants are completed.

  BRUSHING   — large flashing prompt + big countdown + live camera
               preview WITH ONNX overlay + live audio meter + live
               accel/gyro plots + roll/pitch/yaw readout. Same widgets
               as the device-check page, so the participant can confirm
               every modality is recording. 3-2-1 lead-in lets them get
               positioned (also used for the activity windows so the
               participant has time to start the activity).

All four modalities record continuously from when this page opens
until Finish. Tagged windows are written to segments.csv with the
canonical key — quadrants in the brushing phase, activity names in the
negative phase. For the brushing-gate task the activity labels all
roll up to `not_brushing`; the activity-specific labels are preserved
for future human-activity-recognition work.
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
from ..config import AppConfig, NEGATIVE_ACTIVITIES, QUADRANTS
from ..storage.session import Session
from ..utils.clock import monotonic_now
from .consent_dialog import ConsentResult
from .theme import DANGER_BUTTON_QSS, PRIMARY_BUTTON_QSS
from .widgets import (
    PALETTE, AudioMeter, BigPrompt, IMUPlot, Pose3DWidget, QuadrantTile,
    VideoPreview, make_card,
)


# Grid slot coordinates for a 2×2 brushing-quadrant tile layout. The
# mapping from quadrant key -> slot is randomized per session (see
# `_random_tile_layout`) so a participant's habitual click pattern
# (e.g., always upper-left first) cannot leak into the labels via any
# slowly-drifting feature. The chosen mapping is recorded in
# metadata.json so post-hoc analysis can audit position bias.
_GRID_SLOTS: tuple[tuple[int, int], ...] = (
    (0, 0), (0, 1), (1, 0), (1, 1),
)

# Same idea, different shape: 1×3 row for the three negative-activity
# tiles. Randomized per session for the same reason.
_ACTIVITY_GRID_SLOTS: tuple[tuple[int, int], ...] = (
    (0, 0), (0, 1), (0, 2),
)


def _random_tile_layout() -> dict[str, tuple[int, int]]:
    keys = [k for k, _ in QUADRANTS]
    slots = list(_GRID_SLOTS)
    random.shuffle(slots)
    return dict(zip(keys, slots))


def _random_activity_layout() -> dict[str, tuple[int, int]]:
    keys = [k for k, _ in NEGATIVE_ACTIVITIES]
    slots = list(_ACTIVITY_GRID_SLOTS)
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
        self._activity_tiles: dict[str, QuadrantTile] = {}
        self._tile_layout: dict[str, tuple[int, int]] = _random_tile_layout()
        self._activity_layout: dict[str, tuple[int, int]] = _random_activity_layout()
        # Phase: "quadrants" (the 4 brushing tiles) → "activities" (the 3
        # negative tiles). Auto-progresses once all 4 quadrants are done.
        self._phase: str = "quadrants"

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

        self.sub = QLabel(self._sub_text_for_phase("quadrants"))
        self.sub.setWordWrap(True)
        self.sub.setStyleSheet(f"color: {PALETTE['text_dim']}; font-size: 13px;")
        outer.addWidget(self.sub)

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

    def _sub_text_for_phase(self, phase: str) -> str:
        secs = int(self.cfg.protocol.seconds_per_region)
        if phase == "quadrants":
            return (
                f"Tap a quadrant below, then brush it for {secs} seconds. "
                "You can repeat any quadrant; the order is up to you. "
                "Tile positions are shuffled each session — read the labels."
            )
        # activities phase
        return (
            f"Brushing complete! Now please pick an activity below "
            f"and do it for {secs} seconds. Tile positions are shuffled — "
            "read the labels."
        )

    def _build_idle_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setSpacing(16)

        # LEFT: stacked tile grids — quadrants (phase 1) and activities
        # (phase 2). Same QHBoxLayout slot, swap by setCurrentIndex().
        self.tiles_stack = QStackedWidget()

        # ---- Phase 1: 2×2 brushing-quadrant grid ----
        quad_widget = QWidget()
        quad_grid = QGridLayout(quad_widget)
        quad_grid.setSpacing(14)
        for key, label in QUADRANTS:
            tile = QuadrantTile(key, label)
            tile.set_target(self.cfg.protocol.seconds_per_region)
            tile.chosen.connect(self._on_tile_chosen)
            self._tiles[key] = tile
            r, c = self._tile_layout[key]
            quad_grid.addWidget(tile, r, c)
        self.tiles_stack.addWidget(quad_widget)

        # ---- Phase 2: 1×3 negative-activity grid ----
        act_widget = QWidget()
        act_grid = QGridLayout(act_widget)
        act_grid.setSpacing(14)
        for key, label in NEGATIVE_ACTIVITIES:
            tile = QuadrantTile(key, label)
            tile.set_target(self.cfg.protocol.seconds_per_region)
            tile.chosen.connect(self._on_tile_chosen)
            self._activity_tiles[key] = tile
            r, c = self._activity_layout[key]
            act_grid.addWidget(tile, r, c)
        self.tiles_stack.addWidget(act_widget)

        self.tiles_stack.setCurrentIndex(0)  # start in quadrants phase
        lay.addWidget(self.tiles_stack, stretch=3)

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
        # 3D pose viewer is the primary IMU readout — it's what the
        # downstream training data actually contains (quaternion from
        # firmware sensor fusion). Accel/gyro plots live below as a
        # secondary "is it streaming?" sanity check.
        self.brush_pose3d = Pose3DWidget()
        imu_layout.addWidget(self.brush_pose3d, stretch=2)
        self.brush_accel_plot = IMUPlot(
            title="Accel (g)", y_range=2.0, units="g",
        )
        self.brush_gyro_plot = IMUPlot(
            title="Gyro (deg/s)", y_range=300.0, units="dps",
        )
        imu_layout.addWidget(self.brush_accel_plot, stretch=1)
        imu_layout.addWidget(self.brush_gyro_plot, stretch=1)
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
        self.session.activity_layout = dict(self._activity_layout)

        out = self.session.root
        self.video.out_dir = out
        self.audio.out_dir = out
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
        # mode without reloading the ONNX models. Brushing phase tracks
        # one hand only; activity phase will bump this to two.
        self.angles.set_max_hands(1)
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
        # Open imu_*.csv files inside the session folder. Runs regardless
        # of whether start() was just called or device-check already had
        # the BLE link up; begin_recording closes any pre-existing CSVs
        # and reopens fresh ones in `out`.
        if self.imu.available() and self.imu.connected:
            try:
                self.imu.begin_recording(out)
            except Exception as e:
                QMessageBox.warning(
                    self, "IMU",
                    f"IMU recording not started: {e}\n\n"
                    "BLE link is up but CSVs are not being written."
                )

        self._recording = True
        self.session_label.setText(f"session: {self.session.root.name}")
        return True

    # ------------------------------------------------------- flow

    def _on_tile_chosen(self, key: str) -> None:
        """Picker click handler — works for both quadrant and activity tiles.

        The label vocabulary union is `QUADRANTS + NEGATIVE_ACTIVITIES`;
        whichever one contains the key supplies the human-readable label.
        Phase 1 (quadrants) prompts "brush X"; phase 2 (activities)
        prompts "do X" so the participant doesn't think we're asking
        them to keep brushing.
        """
        if not self._recording or self._brushing_key is not None:
            return
        all_labels = list(QUADRANTS) + list(NEGATIVE_ACTIVITIES)
        label = next((lab for k, lab in all_labels if k == key), key)
        self._brushing_key = key
        self._brushing_label = label
        self._countdown_left = max(1, self.cfg.protocol.countdown_seconds)
        self.stack.setCurrentWidget(self.brushing_page)
        verb = "brush" if self._phase == "quadrants" else "do"
        self.big_prompt.show_message(
            f"Get ready —\n{verb}  {label.upper()}",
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
        verb = "BRUSH" if self._phase == "quadrants" else "DO"
        self.big_prompt.show_message(
            f"{verb}  {(self._brushing_label or '').upper()}",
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
        tile = (self._tiles.get(self._brushing_key)
                or self._activity_tiles.get(self._brushing_key))
        if tile is not None and elapsed > 0:
            tile.add_seconds(elapsed)

        self._brushing_key = None
        self._brushing_label = None
        self._window_started_mono = None
        self.big_prompt.stop_pulse()
        self.stack.setCurrentWidget(self.idle_page)

        # Auto-progress to the negative-activity phase as soon as the
        # participant has touched all four quadrants at least once,
        # whether or not each one hit the full 30-second target. This
        # is intentionally lenient — partial coverage of all four still
        # counts as "tried each quadrant," and that's the protocol bar
        # we care about. Operator can still hit Finish to skip the
        # activity phase entirely.
        if (self._phase == "quadrants"
                and all(t.seconds() > 0 for t in self._tiles.values())):
            self._enter_activity_phase()
        elif (self._phase == "activities"
                and all(t.seconds() > 0 for t in self._activity_tiles.values())):
            self.session_label.setText(
                f"session: {self.session.root.name if self.session else ''}  "
                f"•  brushing + activities done — click Finish to save"
            )

    def _enter_activity_phase(self) -> None:
        """Swap the idle picker from quadrant tiles to activity tiles.

        Activities (drinking water, washing face, combing hair) often
        involve both hands in frame. Bump landmark detection to two
        hands so we don't lose the second hand's data.
        """
        self._phase = "activities"
        self.angles.set_max_hands(2)
        self.tiles_stack.setCurrentIndex(1)
        self.sub.setText(self._sub_text_for_phase("activities"))
        self.session_label.setText(
            f"session: {self.session.root.name if self.session else ''}  "
            f"•  brushing complete — pick a non-brushing activity, "
            f"or hit Finish to stop"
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
            act_covered = sum(1 for t in self._activity_tiles.values() if t.is_done())
            QMessageBox.information(
                self, "Session complete",
                f"Saved to:\n{meta.parent}\n\n"
                f"Quadrants completed: {covered} / {len(self._tiles)}\n"
                f"Activities completed: {act_covered} / {len(self._activity_tiles)}\n"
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
        landmarks = self.angles.latest_landmarks() if self.angles else {}
        latest_angles = self.angles.latest() if self.angles else None
        if latest_angles is not None:
            wrist_pitch, wrist_roll = latest_angles
        else:
            wrist_pitch = wrist_roll = None

        if frame is not None:
            target = (self.brushing_preview
                      if self.stack.currentWidget() is self.brushing_page
                      else self.idle_preview)
            target.show_frame(
                frame,
                landmarks=landmarks,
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
                qw, qx, qy, qz = self.imu.quaternion()
                self.brush_pose3d.set_quaternion(
                    qw, qx, qy, qz,
                    calibration=self.imu.calibration_accuracy(),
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
