"""Labeled brushing-collection page.

The session has two visual states inside this page:

  IDLE      — 2×2 grid of large quadrant tiles + small live preview +
              progress + "Finish session" button. Functions as both
              the picker and the pause-between-sectors screen — the
              participant chooses which quadrant to brush next, or
              repeats one, or finishes.

  BRUSHING  — large flashing prompt ("BRUSH UPPER LEFT"), big
              countdown timer, small live preview, and a "Stop early"
              escape hatch. A 3-2-1 lead-in lets the participant get
              the brush in position before the labelled window starts.

All four modalities record continuously from the moment this page
opens until the operator hits Finish. Tagged brushing windows are
written to segments.csv with the canonical quadrant key — those are
the supervised slices for downstream training. The full continuous
data is kept too, so post-hoc relabeling stays possible.
"""

from __future__ import annotations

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
from .widgets import BigPrompt, QuadrantTile, VideoPreview, make_card


# Visual layout for the 2×2 tile grid. Mirrors the participant's view
# of their own mouth — upper row = upper jaw, left column = the
# participant's left side as seen in the (already mirrored) camera.
_TILE_POSITIONS: dict[str, tuple[int, int]] = {
    "upper_left":  (0, 0),
    "upper_right": (0, 1),
    "lower_left":  (1, 0),
    "lower_right": (1, 1),
}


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

        self._build_ui()
        self._wire()

        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._tick_timer.start(50)  # 20 Hz UI refresh

        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(1000)
        self._countdown_timer.timeout.connect(self._countdown_step)

    # ------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(12)

        # Header — recording indicator + session id
        head = QHBoxLayout()
        title = QLabel("Recording")
        title.setStyleSheet(
            "font-size: 22px; font-weight: 700; color: #f0f0f0; "
            "background: transparent; border: none;"
        )
        head.addWidget(title)
        self._rec_dot = QLabel("●")
        self._rec_dot.setStyleSheet(
            "color: #e04444; font-size: 22px; padding-left: 6px; "
            "background: transparent; border: none;"
        )
        head.addWidget(self._rec_dot)
        head.addStretch(1)
        self.session_label = QLabel("starting…")
        self.session_label.setStyleSheet(
            "color: #aaaaaa; font-size: 13px; "
            "background: transparent; border: none;"
        )
        head.addWidget(self.session_label)
        outer.addLayout(head)

        sub = QLabel(
            f"Tap a quadrant below, then brush it for "
            f"{int(self.cfg.protocol.seconds_per_region)} seconds. "
            "You can repeat any quadrant; the order is up to you."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(
            "color: #aaaaaa; font-size: 13px; "
            "background: transparent; border: none;"
        )
        outer.addWidget(sub)

        # Body: stack of two pages — IDLE picker / BRUSHING window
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
            "color: #888888; font-size: 12px; font-family: monospace; "
            "background: transparent; border: none;"
        )
        footer.addWidget(self.devices_label, stretch=1)

        self.btn_done = QPushButton("Finish session")
        self.btn_done.setStyleSheet(
            "QPushButton { font-size: 14px; font-weight: 600; "
            "  padding: 10px 20px; background: #2d6cdf; color: white; "
            "  border-radius: 6px; } "
            "QPushButton:hover { background: #3a7cf0; }"
        )
        footer.addWidget(self.btn_done)
        outer.addLayout(footer)

    def _build_idle_page(self) -> QWidget:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setSpacing(16)

        # LEFT: 2×2 quadrant tile grid
        tiles_widget = QWidget()
        grid = QGridLayout(tiles_widget)
        grid.setSpacing(14)
        for key, label in QUADRANTS:
            tile = QuadrantTile(key, label)
            tile.set_target(self.cfg.protocol.seconds_per_region)
            tile.chosen.connect(self._on_quadrant_chosen)
            self._tiles[key] = tile
            r, c = _TILE_POSITIONS[key]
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
        tip.setStyleSheet(
            "color: #888888; font-size: 12px; "
            "background: transparent; border: none;"
        )
        right_layout.addWidget(tip)
        lay.addWidget(right_card, stretch=2)

        return page

    def _build_brushing_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setSpacing(8)

        self.big_prompt = BigPrompt()
        self.big_prompt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        lay.addWidget(self.big_prompt, stretch=2)

        self.timer_label = QLabel("")
        self.timer_label.setAlignment(Qt.AlignCenter)
        self.timer_label.setStyleSheet(
            "font-size: 80px; font-weight: 800; color: #f0f0f0; "
            "background: transparent; border: none;"
        )
        lay.addWidget(self.timer_label, stretch=2)

        # Inline preview so the participant can sanity-check framing
        # without losing sight of the prompt above.
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.brushing_preview = VideoPreview()
        self.brushing_preview.setMinimumSize(240, 180)
        self.brushing_preview.setMaximumSize(360, 270)
        bottom.addWidget(self.brushing_preview)
        bottom.addStretch(1)
        lay.addLayout(bottom, stretch=2)

        # Stop-early button (escape hatch — never the primary path)
        controls = QHBoxLayout()
        controls.addStretch(1)
        self.btn_stop_window = QPushButton("Stop this quadrant")
        self.btn_stop_window.setStyleSheet(
            "QPushButton { font-size: 13px; padding: 8px 16px; "
            "  background: #2a2a2a; color: #ddd; border-radius: 6px; } "
            "QPushButton:hover { background: #3a3a3a; }"
        )
        controls.addWidget(self.btn_stop_window)
        controls.addStretch(1)
        lay.addLayout(controls)
        return page

    def _wire(self) -> None:
        self.btn_done.clicked.connect(self._on_done)
        self.btn_stop_window.clicked.connect(self._on_stop_window)

    # ------------------------------------------------------- public

    def begin_session(self) -> bool:
        """Open per-session folder + start every recorder. True on success."""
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

        out = self.session.root
        self.video.out_dir = out
        self.audio.out_dir = out
        self.imu.out_dir = out
        self.angles.set_out_dir(out)

        # Reverse-order teardown if any modality fails to start.
        started: list[str] = []
        try:
            self.video.start();  started.append("video")
            self.audio.start();  started.append("audio")
        except Exception as e:
            QMessageBox.critical(self, "Start failed", str(e))
            self._tear_down(started)
            return False

        # Angles is already running in preview mode — switch to write-mode
        # without reloading the ONNX models.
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

        # IMU is best-effort — never blocks the session.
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
            f"Get ready —\nbrush {label.upper()}",
            color="#e8c044",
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
            f"BRUSH {(self._brushing_label or '').upper()}",
            color="#3ad06b",
            pulsing=True,
        )
        if self.session is not None:
            self.session.begin_segment(self._brushing_key)

    def _end_brushing_window(self, completed: bool) -> None:
        if self._brushing_key is None:
            return
        # Close the segment and credit the tile with whatever time was
        # actually brushed (capped at the target so a long press doesn't
        # over-count).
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

        # If all four quadrants are now done, gently nudge the operator.
        if completed and all(t.is_done() for t in self._tiles.values()):
            self.session_label.setText(
                f"session: {self.session.root.name if self.session else ''}  "
                f"•  all 4 quadrants done — click Finish to save"
            )

    def _on_stop_window(self) -> None:
        if self._brushing_key is None:
            return
        # Aborting during the lead-in: no segment was opened yet, just
        # bail back to the picker without recording anything.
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
                        "connected": self.imu.connected},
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

        # Brushing-window timer
        if self._window_started_mono is not None and not self._countdown_timer.isActive():
            elapsed = monotonic_now() - self._window_started_mono
            remaining = self.cfg.protocol.seconds_per_region - elapsed
            if remaining <= 0:
                self.timer_label.setText("0")
                self._end_brushing_window(completed=True)
            else:
                # +1 so we show "10" → "1" rather than "9" → "0"
                self.timer_label.setText(f"{int(remaining) + 1}")

        # Footer status line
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
