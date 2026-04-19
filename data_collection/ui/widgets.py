"""Reusable widgets: video preview, audio meter, IMU plot, status light."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QLabel, QSizePolicy, QWidget


# ---------------------------------------------------------------- VideoPreview

class VideoPreview(QLabel):
    """Shows the latest frame from VideoRecorder.latest_frame()."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #111; color: #888;")
        self.setAlignment(Qt.AlignCenter)
        self.setText("(no camera signal)")

    def show_frame(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        h, w = frame_bgr.shape[:2]
        # OpenCV is BGR; QImage wants RGB. cv.cvtColor would pull cv2 in;
        # do the channel swap with numpy to keep the import surface small.
        rgb = frame_bgr[:, :, ::-1].copy()
        img = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(pix)


# ---------------------------------------------------------------- AudioMeter

class AudioMeter(QWidget):
    """Horizontal VU meter — confirms the mic is picking up sound."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(20)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._level = 0.0  # 0..1

    def set_level(self, lvl: float) -> None:
        self._level = max(0.0, min(1.0, float(lvl)))
        self.update()

    def paintEvent(self, _ev) -> None:  # noqa: N802 (Qt signature)
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#222"))
        bar_w = int(w * self._level)
        # Green → yellow → red gradient, depending on level.
        if self._level < 0.6:
            color = QColor("#3ad06b")
        elif self._level < 0.85:
            color = QColor("#e8c044")
        else:
            color = QColor("#e04444")
        p.fillRect(0, 0, bar_w, h, color)
        # Tick marks every 10 %.
        p.setPen(QPen(QColor("#555")))
        for i in range(1, 10):
            x = int(w * i / 10)
            p.drawLine(x, 0, x, h)


# ---------------------------------------------------------------- IMUPlot

class IMUPlot(QWidget):
    """Tiny scrolling plot of the 3-axis accelerometer."""

    HISTORY = 200  # samples shown

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._x: deque[float] = deque(maxlen=self.HISTORY)
        self._y: deque[float] = deque(maxlen=self.HISTORY)
        self._z: deque[float] = deque(maxlen=self.HISTORY)

    def push(self, ax: float, ay: float, az: float) -> None:
        self._x.append(ax); self._y.append(ay); self._z.append(az)
        self.update()

    def clear(self) -> None:
        self._x.clear(); self._y.clear(); self._z.clear()
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(320, 120)

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0d0d0d"))

        if not self._x:
            p.setPen(QPen(QColor("#777")))
            p.drawText(self.rect(), Qt.AlignCenter, "(no IMU data)")
            return

        # Auto-scale ±2 g window (typical brushing signal sits well inside).
        rng = 2.0
        mid = h // 2
        p.setPen(QPen(QColor("#333")))
        p.drawLine(0, mid, w, mid)

        def _draw(series: deque, color: str) -> None:
            if len(series) < 2:
                return
            p.setPen(QPen(QColor(color), 1))
            n = len(series)
            sx = w / max(n - 1, 1)
            prev = None
            for i, v in enumerate(series):
                y = mid - int((v / rng) * (mid - 4))
                y = max(2, min(h - 2, y))
                x = int(i * sx)
                if prev is not None:
                    p.drawLine(prev[0], prev[1], x, y)
                prev = (x, y)

        _draw(self._x, "#e04444")
        _draw(self._y, "#3ad06b")
        _draw(self._z, "#4d8ff0")


# ---------------------------------------------------------------- StatusLight

class StatusLight(QLabel):
    """Coloured dot + label, e.g. 'Camera: Connected'."""

    def __init__(self, label: str, parent=None) -> None:
        super().__init__(parent)
        self._label = label
        self._state = "unknown"
        self._refresh()

    def set_state(self, state: str) -> None:
        """state ∈ {'unknown', 'connected', 'recording', 'error'}."""
        self._state = state
        self._refresh()

    def _refresh(self) -> None:
        colors = {
            "unknown": "#888",
            "connected": "#3ad06b",
            "recording": "#e04444",
            "error": "#e08c44",
        }
        c = colors.get(self._state, "#888")
        text = self._state.replace("_", " ").title()
        self.setText(
            f'<span style="color:{c};font-size:18px;">●</span> '
            f'<b>{self._label}:</b> {text}'
        )
