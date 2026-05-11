"""Reusable widgets — light, professional theme.

Pieces:

  VideoPreview   — latest BGR frame, with optional 21-pt hand skeleton
                   + brush-yaw arrow + per-frame angle readout overlay.
  AudioMeter     — VU bar with decaying peak hold so a one-time tap is
                   still visible after it ends.
  IMUPlot        — tri-axis scrolling line plot. Tracks recent motion
                   energy so callers can auto-pass on a wiggle.
  Pose3DWidget   — live wrist orientation from a quaternion: wireframe
                   brick + three coloured axes, isometric view. Also
                   shows derived Euler readout + magnetometer
                   calibration accuracy.
  StatusLight    — coloured dot + label.
  BigPrompt      — large, eye-catching label with a soft colour pulse.
                   Pulse is on text colour only, so layout doesn't jiggle.
  QuadrantTile   — large tap target for picking a mouth quadrant; shows
                   total brushed-seconds + a ✓ when target is met.
  make_card      — small helper for the white "card" panels.

All custom-painted widgets repaint via update() and stay cheap at the
20 Hz UI tick.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np
from PyQt5.QtCore import QPropertyAnimation, QSize, Qt, pyqtProperty, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)


# Light-theme palette. Keep these consistent across all custom widgets
# so the painted ones (plots, meter) match the QSS-styled ones.
PALETTE = {
    "bg":           "#f5f5f7",
    "card":         "#ffffff",
    "border":       "#dcdcdc",
    "border_soft":  "#ebebeb",
    "text":         "#1a1a1a",
    "text_dim":     "#555555",
    "text_mute":    "#888888",
    "primary":      "#2d6cdf",
    "success":      "#1f9d57",
    "warning":      "#d49500",
    "error":        "#c53030",
    "x_axis":       "#d62728",  # plot x = red
    "y_axis":       "#2ca02c",  # plot y = green
    "z_axis":       "#1f77b4",  # plot z = blue
    "grid":         "#e6e6e6",
    "axis":         "#cccccc",
}


# MediaPipe-style hand-skeleton edges over the 21-point landmark layout.
HAND_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
)


# ---------------------------------------------------------------- VideoPreview

class VideoPreview(QLabel):
    """Live BGR frame, optionally annotated with hand landmarks + angles."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            "QLabel { background-color: #1a1a1a; color: #888; "
            "border: 1px solid " + PALETTE["border"] + "; border-radius: 6px; }"
        )
        self.setAlignment(Qt.AlignCenter)
        self.setText("(no camera signal)")

    def show_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks=None,
        wrist_pitch_deg: Optional[float] = None,
        wrist_roll_deg: Optional[float] = None,
    ) -> None:
        """Render a video frame, optionally overlaying hand landmarks.

        `landmarks` may be:
          * `None` — no overlay
          * a single `(21, 2)` ndarray — single-hand legacy path
          * a `dict[str, np.ndarray]` keyed by "L"/"R" — multi-hand
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1].copy()
        img = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        # Normalize to dict form so the overlay code has one path.
        if isinstance(landmarks, dict):
            hand_dict = landmarks
        elif landmarks is not None:
            hand_dict = {"R": landmarks}  # legacy single-hand call
        else:
            hand_dict = {}
        if hand_dict or wrist_pitch_deg is not None or wrist_roll_deg is not None:
            pix = self._draw_overlay(
                pix, w, h, hand_dict,
                wrist_pitch_deg, wrist_roll_deg,
            )
        self.setPixmap(pix)

    # Per-hand colors. Right hand keeps the legacy cyan; left hand gets
    # magenta so two-handed activities are visually distinguishable.
    _HAND_COLORS = {
        "R": (QColor(40, 170, 255, 235), QColor(255, 200, 60, 240)),   # cyan + amber joints
        "L": (QColor(255, 90, 200, 235), QColor(255, 200, 60, 240)),   # magenta + amber joints
    }

    def _draw_overlay(
        self,
        pix: QPixmap,
        src_w: int,
        src_h: int,
        hand_dict: dict,
        wrist_pitch_deg: Optional[float],
        wrist_roll_deg: Optional[float],
    ) -> QPixmap:
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing, True)
        sx = pix.width() / max(src_w, 1)
        sy = pix.height() / max(src_h, 1)

        for hand_label, lm in hand_dict.items():
            if lm is None or len(lm) < 21:
                continue
            skel_color, joint_color = self._HAND_COLORS.get(
                hand_label, self._HAND_COLORS["R"]
            )
            pts = [(float(p[0]) * sx, float(p[1]) * sy) for p in lm[:, :2]]

            pen = QPen(skel_color)
            pen.setWidth(2)
            painter.setPen(pen)
            for a, b in HAND_EDGES:
                ax, ay = pts[a]
                bx, by = pts[b]
                painter.drawLine(int(ax), int(ay), int(bx), int(by))

            painter.setPen(Qt.NoPen)
            painter.setBrush(joint_color)
            for x, y in pts:
                painter.drawEllipse(int(x) - 3, int(y) - 3, 6, 6)

        # Note: a "brush direction" arrow used to be drawn here from
        # index-MCP along the index finger. Removed because that vector
        # has nothing to do with where the brush handle actually points
        # under a normal closed-fist toothbrush grip — see the
        # `brush_yaw_deg` discussion in Multi_modal_TB/architecture.md.

        if hand_dict:
            tag = (f"● {len(hand_dict)} hand{'s' if len(hand_dict) > 1 else ''} detected "
                   f"({'/'.join(sorted(hand_dict))})")
            painter.setFont(_bold_font(painter, 10))
            tw = painter.fontMetrics().horizontalAdvance(tag)
            painter.fillRect(6, 6, tw + 14, 22, QColor(0, 0, 0, 150))
            painter.setPen(QColor(120, 255, 180))
            painter.drawText(13, 22, tag)

        # Angle readout, top-right
        if wrist_pitch_deg is not None or wrist_roll_deg is not None:
            painter.setFont(_regular_font(painter, 10))
            parts = []
            if wrist_pitch_deg is not None:
                parts.append(f"pitch {wrist_pitch_deg:+5.0f}°")
            if wrist_roll_deg is not None:
                parts.append(f"roll {wrist_roll_deg:+5.0f}°")
            text = "   ".join(parts)
            tw = painter.fontMetrics().horizontalAdvance(text)
            painter.fillRect(pix.width() - tw - 18, 6, tw + 14, 22,
                             QColor(0, 0, 0, 150))
            painter.setPen(QColor(240, 240, 240))
            painter.drawText(pix.width() - tw - 11, 22, text)

        painter.end()
        return pix


def _regular_font(p: QPainter, pt: int):
    f = p.font(); f.setPointSize(pt); f.setBold(False); return f


def _bold_font(p: QPainter, pt: int):
    f = p.font(); f.setPointSize(pt); f.setBold(True); return f


# ---------------------------------------------------------------- AudioMeter

class AudioMeter(QWidget):
    """Horizontal VU meter with a decaying peak indicator."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(28)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._level = 0.0
        self._peak = 0.0

    def set_level(self, lvl: float) -> None:
        self._level = max(0.0, min(1.0, float(lvl)))
        self._peak = max(self._level, self._peak * 0.96)
        self.update()

    def peak(self) -> float:
        return self._peak

    def reset_peak(self) -> None:
        self._peak = 0.0
        self.update()

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()

        # Track
        p.fillRect(0, 0, w, h, QColor("#eef0f3"))
        p.setPen(QPen(QColor(PALETTE["border"])))
        p.drawRect(0, 0, w - 1, h - 1)

        bar_w = int(w * self._level)
        if self._level < 0.6:
            color = QColor(PALETTE["success"])
        elif self._level < 0.85:
            color = QColor(PALETTE["warning"])
        else:
            color = QColor(PALETTE["error"])
        p.fillRect(1, 1, max(0, bar_w - 1), h - 2, color)

        # Peak indicator
        if self._peak > 0:
            x = int(w * self._peak)
            p.setPen(QPen(QColor("#222"), 2))
            p.drawLine(x, 1, x, h - 1)

        # Tick marks every 10%
        p.setPen(QPen(QColor("#cfcfcf")))
        for i in range(1, 10):
            x = int(w * i / 10)
            p.drawLine(x, 0, x, h)


# ---------------------------------------------------------------- IMUPlot

class IMUPlot(QWidget):
    """Scrolling tri-axis line plot, used for both accel and gyro panes."""

    HISTORY = 200

    def __init__(
        self,
        title: str = "",
        y_range: float = 2.0,
        units: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._title = title
        self._range = y_range
        self._units = units
        self._x: deque[float] = deque(maxlen=self.HISTORY)
        self._y: deque[float] = deque(maxlen=self.HISTORY)
        self._z: deque[float] = deque(maxlen=self.HISTORY)
        self._energy = 0.0  # EMA of |Δsample| — coarse motion hint

    def push(self, ax: float, ay: float, az: float) -> None:
        self._x.append(ax); self._y.append(ay); self._z.append(az)
        if len(self._x) >= 2:
            d = (abs(self._x[-1] - self._x[-2])
                 + abs(self._y[-1] - self._y[-2])
                 + abs(self._z[-1] - self._z[-2]))
            self._energy = 0.85 * self._energy + 0.15 * d
        self.update()

    def energy(self) -> float:
        return self._energy

    def clear(self) -> None:
        self._x.clear(); self._y.clear(); self._z.clear()
        self._energy = 0.0
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(320, 110)

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        # Plot card
        p.fillRect(0, 0, w, h, QColor("#fbfbfc"))
        p.setPen(QPen(QColor(PALETTE["border_soft"])))
        p.drawRect(0, 0, w - 1, h - 1)

        if self._title:
            p.setPen(QColor(PALETTE["text_dim"]))
            p.setFont(_regular_font(p, 9))
            p.drawText(10, 16, self._title)

        if not self._x:
            p.setPen(QPen(QColor(PALETTE["text_mute"])))
            p.drawText(self.rect(), Qt.AlignCenter, "(waiting for data)")
            return

        rng = self._range
        mid = h // 2

        # Centre/zero axis
        p.setPen(QPen(QColor(PALETTE["axis"]), 1, Qt.DashLine))
        p.drawLine(0, mid, w, mid)

        def _draw(series: deque, color: str) -> None:
            if len(series) < 2:
                return
            p.setPen(QPen(QColor(color), 1.5))
            n = len(series)
            sx = w / max(n - 1, 1)
            prev = None
            for i, v in enumerate(series):
                yv = mid - int((v / rng) * (mid - 6))
                yv = max(2, min(h - 2, yv))
                xv = int(i * sx)
                if prev is not None:
                    p.drawLine(prev[0], prev[1], xv, yv)
                prev = (xv, yv)

        _draw(self._x, PALETTE["x_axis"])
        _draw(self._y, PALETTE["y_axis"])
        _draw(self._z, PALETTE["z_axis"])

        # Latest values, top-right
        p.setPen(QColor(PALETTE["text_mute"]))
        p.setFont(_regular_font(p, 9))
        latest = (f"x={self._x[-1]:+.2f}  y={self._y[-1]:+.2f}  "
                  f"z={self._z[-1]:+.2f}")
        if self._units:
            latest += f" {self._units}"
        tw = p.fontMetrics().horizontalAdvance(latest)
        p.drawText(w - tw - 10, 16, latest)


# ---------------------------------------------------------------- Pose3DWidget

# Z-up isometric view. Camera positioned at world (1, 1, 1) looking at the
# origin, with world Z (yaw axis) as the up reference. After projection:
#   world X (roll axis, red)   → bottom-left of screen
#   world Y (pitch axis, green) → bottom-right of screen
#   world Z (yaw axis, blue)   → straight up
# This matches the IMU's natural body frame on a wrist puck: Z perpendicular
# to the puck's flat face, so a flat-laying puck renders upright on screen.
#
# Each row is a camera-axis direction expressed in world coords:
#   row 0 → screen-right
#   row 1 → screen-up
#   row 2 → screen-depth (toward viewer)
_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)
_SQRT6 = math.sqrt(6.0)

_VIEW_MATRIX = (
    (-1.0 / _SQRT2,  1.0 / _SQRT2,  0.0),
    (-1.0 / _SQRT6, -1.0 / _SQRT6,  2.0 / _SQRT6),
    ( 1.0 / _SQRT3,  1.0 / _SQRT3,  1.0 / _SQRT3),
)


def _quat_to_matrix(qw: float, qx: float, qy: float, qz: float) -> tuple:
    """Quaternion -> 3x3 rotation matrix (row-major tuple-of-tuples)."""
    n = qw * qw + qx * qx + qy * qy + qz * qz
    if n < 1e-9:
        # Degenerate (puck just powered up). Identity.
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    s = 2.0 / n
    xx = qx * qx * s; yy = qy * qy * s; zz = qz * qz * s
    xy = qx * qy * s; xz = qx * qz * s; yz = qy * qz * s
    wx = qw * qx * s; wy = qw * qy * s; wz = qw * qz * s
    return (
        (1.0 - (yy + zz), xy - wz,         xz + wy),
        (xy + wz,         1.0 - (xx + zz), yz - wx),
        (xz - wy,         yz + wx,         1.0 - (xx + yy)),
    )


def _mat_mul(a: tuple, b: tuple) -> tuple:
    """3x3 matrix multiply."""
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _mat_vec(m: tuple, v: tuple) -> tuple:
    """3x3 matrix * 3-vector."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


class Pose3DWidget(QWidget):
    """Live 3D orientation viewer driven by a quaternion.

    Renders three body-frame axes (X red, Y green, Z blue) and a small
    wireframe cuboid (the "wrist brick") rotated by the latest quaternion.
    View is fixed isometric so the participant can read absolute pose
    changes — when they rotate the puck, the on-screen brick rotates the
    same way.

    The widget is data-driven only: call `set_quaternion(qw, qx, qy, qz)`
    each UI tick. Repaint cost is dominated by ~30 line draws; safe at 20 Hz.
    """

    # Wireframe brick proportions roughly matching the MetaMotion puck on
    # a watch strap. Aspect emphasizes the long axis so rotations are easy
    # to read; absolute scale is set by the widget paint code.
    _BRICK_HALF = (0.55, 0.20, 0.10)

    # Cuboid corners as ±half-extents. Index order is for the edge list below.
    _BRICK_CORNERS = (
        (-1, -1, -1), (+1, -1, -1), (+1, +1, -1), (-1, +1, -1),
        (-1, -1, +1), (+1, -1, +1), (+1, +1, +1), (-1, +1, +1),
    )
    _BRICK_EDGES = (
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
        (4, 5), (5, 6), (6, 7), (7, 4),  # top face
        (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
    )

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Identity quaternion — puck pointing along world X.
        self._qw, self._qx, self._qy, self._qz = 1.0, 0.0, 0.0, 0.0
        self._calibration: int = 0
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._has_data = False

    def set_quaternion(
        self,
        qw: float, qx: float, qy: float, qz: float,
        calibration: int = 0,
    ) -> None:
        self._qw, self._qx, self._qy, self._qz = qw, qx, qy, qz
        self._calibration = max(0, min(3, int(calibration)))
        # Derive Euler for the readout (matches firmware EulerAngle output).
        # Standard aerospace yaw-pitch-roll from quaternion.
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        self._roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))
        sinp = 2.0 * (qw * qy - qz * qx)
        sinp = max(-1.0, min(1.0, sinp))
        self._pitch = math.degrees(math.asin(sinp))
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        self._yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        self._has_data = True
        self.update()

    def clear(self) -> None:
        self._qw, self._qx, self._qy, self._qz = 1.0, 0.0, 0.0, 0.0
        self._roll = self._pitch = self._yaw = 0.0
        self._has_data = False
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(280, 200)

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()

        # Background card
        p.fillRect(0, 0, w, h, QColor("#fbfbfc"))
        p.setPen(QPen(QColor(PALETTE["border_soft"])))
        p.drawRect(0, 0, w - 1, h - 1)

        if not self._has_data:
            p.setPen(QPen(QColor(PALETTE["text_mute"])))
            p.drawText(self.rect(), Qt.AlignCenter, "(waiting for IMU)")
            return

        # Combine body rotation with the fixed view rotation.
        body = _quat_to_matrix(self._qw, self._qx, self._qy, self._qz)
        view = _VIEW_MATRIX
        full = _mat_mul(view, body)

        cx, cy = w / 2.0, h / 2.0 + 6
        scale = min(w, h) * 0.32

        def project(v):
            r = _mat_vec(full, v)
            # Orthographic xy projection. Screen y is inverted (Qt origin top-left).
            return (cx + r[0] * scale, cy - r[1] * scale)

        # ----- wireframe brick -----
        hx, hy, hz = self._BRICK_HALF
        corners_2d = [
            project((cx_ * hx, cy_ * hy, cz_ * hz))
            for cx_, cy_, cz_ in self._BRICK_CORNERS
        ]
        p.setPen(QPen(QColor(PALETTE["text_dim"]), 1.5))
        for a, b in self._BRICK_EDGES:
            ax_, ay_ = corners_2d[a]
            bx_, by_ = corners_2d[b]
            p.drawLine(int(ax_), int(ay_), int(bx_), int(by_))

        # ----- body axes -----
        # Slightly longer than the brick so they read as direction arrows
        # protruding from the puck. X = roll axis, Y = pitch axis, Z = yaw axis.
        axes = (
            ((1.0, 0.0, 0.0), PALETTE["x_axis"], "X"),
            ((0.0, 1.0, 0.0), PALETTE["y_axis"], "Y"),
            ((0.0, 0.0, 1.0), PALETTE["z_axis"], "Z"),
        )
        origin = project((0.0, 0.0, 0.0))
        for axis, color, label in axes:
            tip = project((axis[0] * 0.85, axis[1] * 0.85, axis[2] * 0.85))
            p.setPen(QPen(QColor(color), 2.5))
            p.drawLine(int(origin[0]), int(origin[1]),
                       int(tip[0]), int(tip[1]))
            # Filled circle at the tip so the axis direction is unambiguous
            # even when the line is foreshortened.
            p.setBrush(QColor(color))
            p.drawEllipse(int(tip[0] - 3), int(tip[1] - 3), 6, 6)
            p.setPen(QColor(color))
            p.setFont(_bold_font(p, 9))
            p.drawText(int(tip[0] + 5), int(tip[1] + 4), label)

        # ----- readout: Euler + mag calibration -----
        p.setPen(QColor(PALETTE["text_dim"]))
        p.setFont(_regular_font(p, 9))
        rpy = (f"roll {self._roll:+6.1f}°   "
               f"pitch {self._pitch:+6.1f}°   "
               f"yaw {self._yaw:+6.1f}°")
        p.drawText(10, h - 22, rpy)

        cal_text = f"mag cal: {self._calibration}/3"
        cal_color = (PALETTE["error"] if self._calibration == 0
                     else PALETTE["warning"] if self._calibration < 2
                     else PALETTE["success"])
        p.setPen(QColor(cal_color))
        p.drawText(10, h - 8, cal_text)


# ---------------------------------------------------------------- StatusLight

class StatusLight(QLabel):
    """Coloured dot + label, e.g. '● Camera: Connected'."""

    _COLORS = {
        "unknown":    PALETTE["text_mute"],
        "connecting": PALETTE["primary"],
        "connected":  PALETTE["primary"],
        "ok":         PALETTE["success"],
        "recording":  PALETTE["error"],
        "error":      PALETTE["warning"],
    }

    def __init__(self, label: str, parent=None) -> None:
        super().__init__(parent)
        self._label = label
        self._state = "unknown"
        self.setStyleSheet("background: transparent; border: none;")
        self._refresh()

    def set_state(self, state: str) -> None:
        self._state = state
        self._refresh()

    def state(self) -> str:
        return self._state

    def _refresh(self) -> None:
        c = self._COLORS.get(self._state, PALETTE["text_mute"])
        text = self._state.replace("_", " ").title()
        self.setText(
            f'<span style="color:{c};font-size:18px;">●</span> '
            f'<span style="color:{PALETTE["text"]};">'
            f'<b>{self._label}:</b> {text}</span>'
        )


# ---------------------------------------------------------------- BigPrompt

class BigPrompt(QLabel):
    """Big, attention-grabbing prompt with a soft colour pulse.

    Pulse is on text colour only — the layout doesn't jiggle.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self._base_color = PALETTE["success"]
        self._pulse = 0.0
        self._anim = QPropertyAnimation(self, b"pulse")
        self._anim.setDuration(900)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setLoopCount(-1)
        self._refresh_style()

    def get_pulse(self) -> float:
        return self._pulse

    def set_pulse(self, v: float) -> None:
        self._pulse = float(v)
        self._refresh_style()

    pulse = pyqtProperty(float, fget=get_pulse, fset=set_pulse)

    def show_message(
        self,
        text: str,
        color: Optional[str] = None,
        pulsing: bool = True,
    ) -> None:
        self._base_color = color or PALETTE["success"]
        self.setText(text)
        if pulsing:
            self._anim.stop()
            self._anim.setDirection(QPropertyAnimation.Forward)
            self._anim.start()
        else:
            self._anim.stop()
            self._pulse = 0.0
            self._refresh_style()

    def stop_pulse(self) -> None:
        self._anim.stop()
        self._pulse = 0.0
        self._refresh_style()

    def _refresh_style(self) -> None:
        # Triangle wave so colour rises and falls smoothly each loop.
        # Range: full saturation → ~70% lightness blend with base.
        t = abs((self._pulse * 2.0) - 1.0)
        alpha = int(255 - 70 * (1 - t))
        rgb = _hex_to_rgb(self._base_color)
        self.setStyleSheet(
            f"font-size: 40px; font-weight: 800; "
            f"color: rgba({rgb}, {alpha}); "
            f"letter-spacing: 1px; padding: 12px;"
            f"background: transparent; border: none;"
        )


def _hex_to_rgb(hex_str: str) -> str:
    s = hex_str.lstrip("#")
    return f"{int(s[0:2], 16)},{int(s[2:4], 16)},{int(s[4:6], 16)}"


# ---------------------------------------------------------------- QuadrantTile

class QuadrantTile(QPushButton):
    """Big tappable tile representing one of the four mouth quadrants."""

    chosen = pyqtSignal(str)

    def __init__(self, key: str, label: str, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self._label = label
        self._seconds = 0.0
        self._target = 20.0
        self.setMinimumSize(220, 130)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.clicked.connect(lambda: self.chosen.emit(self.key))
        self._refresh()

    def add_seconds(self, secs: float) -> None:
        self._seconds += float(secs)
        self._refresh()

    def set_target(self, secs: float) -> None:
        self._target = float(secs)
        self._refresh()

    def reset(self) -> None:
        self._seconds = 0.0
        self._refresh()

    def is_done(self) -> bool:
        return self._seconds >= self._target

    def seconds(self) -> float:
        return self._seconds

    def _refresh(self) -> None:
        check = "✓ " if self.is_done() else ""
        self.setText(
            f"{check}{self._label}\n\n"
            f"{self._seconds:0.0f} s / {int(self._target)} s"
        )
        if self.is_done():
            border = PALETTE["success"]
            bg = "#e8f5ee"
            text = PALETTE["success"]
        else:
            border = PALETTE["border"]
            bg = PALETTE["card"]
            text = PALETTE["text"]
        self.setStyleSheet(
            f"QPushButton {{ font-size: 22px; font-weight: 600; "
            f"color: {text}; background: {bg}; "
            f"border: 2px solid {border}; border-radius: 12px; "
            f"padding: 16px; }} "
            f"QPushButton:hover {{ background: #f3f7ff; "
            f"  border-color: {PALETTE['primary']}; }} "
            f"QPushButton:pressed {{ background: #e8eefb; }} "
            f"QPushButton:disabled {{ color: #aaaaaa; "
            f"  background: #fafafa; border-color: #ececec; }}"
        )


# ---------------------------------------------------------------- make_card

def make_card(title: str = "") -> tuple[QWidget, QVBoxLayout]:
    """Subtly-bordered white card with an optional title row."""
    card = QWidget()
    card.setStyleSheet(
        f"background: {PALETTE['card']}; "
        f"border: 1px solid {PALETTE['border']}; "
        f"border-radius: 8px;"
    )
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    if title:
        t = QLabel(title)
        t.setStyleSheet(
            f"font-size: 13px; font-weight: 600; color: {PALETTE['text']}; "
            "background: transparent; border: none;"
        )
        lay.addWidget(t)
    return card, lay
