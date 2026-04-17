"""
Performance helpers for the Pi pipeline.

Two classes:
  StageTimer   — EMA-smoothed per-stage timings. Use as a context manager.
  FrameGrabber — background-thread VideoCapture reader with a 1-slot latest-frame
                 buffer so the main loop never waits on the camera and always
                 gets the freshest frame (stale frames are dropped, counted).
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Dict, Optional, Tuple

import cv2 as cv


class StageTimer:
    """EMA-smoothed millisecond timings per named stage."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self._ema: Dict[str, float] = {}
        self._last: Dict[str, float] = {}
        self._counts: Dict[str, int] = {}

    def record(self, name: str, ms: float) -> None:
        self._last[name] = ms
        if name in self._ema:
            self._ema[name] = (1.0 - self.alpha) * self._ema[name] + self.alpha * ms
        else:
            self._ema[name] = ms
        self._counts[name] = self._counts.get(name, 0) + 1

    @contextmanager
    def time(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - t0) * 1000.0)

    def ema_ms(self) -> Dict[str, float]:
        return dict(self._ema)

    def format_line(self, order=None) -> str:
        keys = order if order is not None else sorted(self._ema.keys())
        return " ".join(f"{k}={self._ema[k]:.1f}ms" for k in keys if k in self._ema)


class FrameGrabber:
    """
    Threaded camera reader with a single-slot latest-frame buffer.

    The background thread calls cap.read() in a tight loop and overwrites the
    stored frame. Consumers call .read() to get the newest frame; older unread
    frames are dropped (counted in .stats()). This prevents the driver-level
    capture queue from filling up when the main loop is slow.
    """

    def __init__(self, cap: cv.VideoCapture):
        self.cap = cap
        self._latest = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._produced = 0
        self._dropped = 0
        self._read_failures = 0
        self._thread = threading.Thread(target=self._loop, daemon=True, name="FrameGrabber")

    def start(self) -> "FrameGrabber":
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop:
            ret, frame = self.cap.read()
            if not ret:
                self._read_failures += 1
                time.sleep(0.005)
                continue
            with self._lock:
                if self._latest is not None:
                    self._dropped += 1
                self._latest = frame
                self._produced += 1
            self._event.set()

    def read(self, timeout: float = 2.0) -> Tuple[bool, Optional["cv.typing.MatLike"]]:
        if not self._event.wait(timeout):
            return False, None
        with self._lock:
            frame = self._latest
            self._latest = None
            self._event.clear()
        if frame is None:
            return False, None
        return True, frame

    def stats(self) -> Tuple[int, int, int]:
        """(produced, dropped, read_failures)"""
        return self._produced, self._dropped, self._read_failures

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
