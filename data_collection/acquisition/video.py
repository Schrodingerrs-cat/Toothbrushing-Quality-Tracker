"""USB camera capture → MP4 + per-frame timestamp CSV.

Single producer thread:
  1. grabs a BGR frame from cv2.VideoCapture
  2. (optional) eye-blurs it
  3. (optional) hands a copy to the angle extractor
  4. writes to MP4 and appends `(frame_index, t_unix)` to frames.csv
  5. publishes the frame to the UI (latest-only, dropped if stale)

The UI consumer reads via `latest_frame()` — never blocks the writer.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Callable, Optional

import cv2 as cv
import numpy as np

from ..config import VideoConfig, PrivacyConfig
from ..utils.clock import now
from ..utils.eye_blur import EyeBlurrer


FrameHook = Callable[[np.ndarray, int, float], None]


class VideoRecorder:
    def __init__(
        self,
        cfg: VideoConfig,
        privacy: PrivacyConfig,
        out_dir: Path,
        eye_blur: bool = False,
        on_frame: Optional[FrameHook] = None,
    ) -> None:
        self.cfg = cfg
        self.out_dir = out_dir
        self.eye_blur_enabled = eye_blur
        self.on_frame = on_frame  # called from the capture thread, hot path

        self._cap: Optional[cv.VideoCapture] = None
        self._writer: Optional[cv.VideoWriter] = None
        self._csv_fh = None
        self._csv: Optional[csv.writer] = None
        self._blurrer: Optional[EyeBlurrer] = (
            EyeBlurrer(privacy.blur_kernel) if eye_blur else None
        )

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[tuple[np.ndarray, int, float]] = None
        self.frames_written = 0
        self.error: Optional[str] = None

    # -------- public API used by the UI / runner --------

    @staticmethod
    def list_devices() -> list[tuple[int, str]]:
        """List capture cameras as (index, friendly_name).

        On Linux we read `/sys/class/video4linux/videoN/name` — fast and
        gives a nice label. Some webcams expose several sub-device nodes
        with the same name (capture + metadata); we keep the lowest index
        per name. On non-Linux we fall back to probing indices 0..9.
        """
        from pathlib import Path as _Path
        sysfs = _Path("/sys/class/video4linux")
        if sysfs.exists():
            by_name: dict[str, int] = {}
            for p in sorted(sysfs.glob("video*")):
                try:
                    idx = int(p.name.replace("video", ""))
                except ValueError:
                    continue
                name_path = p / "name"
                name = name_path.read_text().strip() if name_path.exists() else f"video{idx}"
                if name not in by_name or idx < by_name[name]:
                    by_name[name] = idx
            return sorted(((i, n) for n, i in by_name.items()), key=lambda t: t[0])
        # Fallback for macOS / Windows: probe a small range.
        devices: list[tuple[int, str]] = []
        for i in range(10):
            cap = cv.VideoCapture(i)
            try:
                if cap.isOpened():
                    devices.append((i, f"Camera {i}"))
            finally:
                cap.release()
        return devices

    def set_device(self, index: int) -> None:
        """Switch to a different camera. Only valid while not recording."""
        if self._thread is not None and self._thread.is_alive():
            return
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.cfg.device_index = index
        self.cfg.device_name = None
        self.open_preview()

    def set_device_name(self, name: str | None) -> None:
        """Pin the camera by substring match against the v4l2 device name.

        /dev/videoN numbering is unstable across reboots and replugs, so
        we resolve the name → index at open time. Only valid while not
        recording.
        """
        if self._thread is not None and self._thread.is_alive():
            return
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.cfg.device_name = name
        self.open_preview()

    def resolved_device_index(self) -> int:
        """Resolve cfg → a concrete /dev/videoN index right now.

        Name takes precedence; if no live device matches, fall back to
        cfg.device_index.
        """
        name = self.cfg.device_name
        if name:
            needle = name.lower()
            for idx, dev_name in self.list_devices():
                if needle in dev_name.lower():
                    return idx
        return self.cfg.device_index

    def open_preview(self) -> bool:
        """Open the camera without starting recording. For device-check."""
        idx = self.resolved_device_index()
        self._cap = cv.VideoCapture(idx)
        self._cap.set(cv.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        self._cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        self._cap.set(cv.CAP_PROP_FPS, self.cfg.fps)
        self._cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            label = f"'{self.cfg.device_name}'" if self.cfg.device_name else f"index {idx}"
            self.error = f"Could not open camera {label}"
            return False
        return True

    def grab_one(self) -> Optional[np.ndarray]:
        """Single-shot for device check. Mirrors recording-time preprocessing."""
        if self._cap is None and not self.open_preview():
            return None
        ok, frame = self._cap.read()
        if not ok:
            return None
        if self.cfg.flip_horizontal:
            frame = cv.flip(frame, 1)
        if self._blurrer is not None:
            frame = self._blurrer.apply(frame)
        return frame

    def start(self) -> None:
        if self._cap is None and not self.open_preview():
            raise RuntimeError(self.error or "camera unavailable")

        self.out_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv.VideoWriter_fourcc(*self.cfg.codec)
        self._writer = cv.VideoWriter(
            str(self.out_dir / "video.mp4"),
            fourcc,
            float(self.cfg.fps),
            (self.cfg.width, self.cfg.height),
        )
        if not self._writer.isOpened():
            raise RuntimeError("Failed to open video writer (codec? path?)")

        self._csv_fh = open(self.out_dir / "frames.csv", "w", newline="")
        self._csv = csv.writer(self._csv_fh)
        self._csv.writerow(["frame_index", "t_unix"])

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="video-rec",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._csv_fh is not None:
            self._csv_fh.close()
            self._csv_fh = None
            self._csv = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def latest_frame(self) -> Optional[tuple[np.ndarray, int, float]]:
        with self._lock:
            return self._latest

    def set_eye_blur(self, on: bool) -> None:
        # Toggle is allowed during preview; locked once recording starts so the
        # written file is internally consistent.
        if self._thread is not None and self._thread.is_alive():
            return
        self.eye_blur_enabled = on
        self._blurrer = EyeBlurrer(self._blurrer.kernel if self._blurrer else 35) if on else None

    # -------- internal --------

    def _loop(self) -> None:
        cap = self._cap
        writer = self._writer
        assert cap is not None and writer is not None
        idx = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                # Don't spin — short sleep then retry.
                self._stop.wait(0.01)
                continue
            if self.cfg.flip_horizontal:
                frame = cv.flip(frame, 1)
            if self._blurrer is not None:
                frame = self._blurrer.apply(frame)

            t = now()
            writer.write(frame)
            if self._csv is not None:
                self._csv.writerow([idx, f"{t:.6f}"])

            with self._lock:
                self._latest = (frame, idx, t)

            if self.on_frame is not None:
                # Hand a *copy* to downstream so eye blur etc. on the writer
                # frame doesn't mutate someone else's view.
                try:
                    self.on_frame(frame.copy(), idx, t)
                except Exception as e:  # never let a hook kill the recorder
                    self.error = f"on_frame hook: {e}"

            idx += 1
            self.frames_written = idx
