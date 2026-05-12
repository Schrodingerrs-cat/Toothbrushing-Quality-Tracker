"""USB microphone capture → WAV + per-block timestamp CSV.

Uses sounddevice (PortAudio) because:
  * works on Linux/macOS/Windows without the libportaudio header dance
    that pyaudio sometimes needs
  * integer dtype (int16) means we can stream straight to a PCM WAV via
    soundfile without resampling

The audio callback runs on PortAudio's thread. After optional digital
gain we append each block to the WAV writer and write one CSV row per
block: wall time for sync plus lightweight RMS/peak so sessions can be
QC'd without loading `audio.wav`.
"""

from __future__ import annotations

import csv
import queue
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import AudioConfig
from ..utils.clock import now


class AudioRecorder:
    def __init__(self, cfg: AudioConfig, out_dir: Path) -> None:
        self.cfg = cfg
        self.out_dir = out_dir
        self.error: Optional[str] = None

        self._stream = None
        self._wav = None
        self._csv_fh = None
        self._csv: Optional[csv.writer] = None
        self._level = 0.0  # 0..1 RMS, for the UI VU meter
        self._level_lock = threading.Lock()
        self._block_index = 0
        self._writer_thread: Optional[threading.Thread] = None
        self._q: "queue.Queue[Optional[tuple[np.ndarray, float]]]" = queue.Queue(maxsize=64)

    # -------- device check --------

    @staticmethod
    def list_devices() -> list[tuple[int, str]]:
        """List available input devices as (index, name) pairs."""
        try:
            import sounddevice as sd  # local import: keep startup fast
        except Exception:
            return []
        try:
            return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
                    if d["max_input_channels"] > 0]
        except Exception:
            return []

    def set_device(self, index: int | None) -> None:
        """Update the input device index. Only valid while not streaming."""
        if self._stream is not None:
            return
        self.cfg.device_index = index
        self.cfg.device_name = None

    def set_device_name(self, name: str | None) -> None:
        """Pin the device by substring match against the live PortAudio name.

        Resolution happens at stream-open time, so the numeric index is
        always recomputed from the current device list — survives a USB
        replug that reorders ALSA cards.
        """
        if self._stream is not None:
            return
        self.cfg.device_name = name

    def resolved_device_index(self) -> int | None:
        """Resolve cfg → a concrete sounddevice index right now.

        Name takes precedence; if no live device matches, fall back to the
        numeric `device_index` (which may be None = system default).
        """
        name = self.cfg.device_name
        if name:
            needle = name.lower()
            for idx, dev_name in self.list_devices():
                if needle in dev_name.lower():
                    return idx
        return self.cfg.device_index

    def negotiate_samplerate(self) -> int:
        """Return a sample rate the resolved device actually accepts.

        Tries cfg.sample_rate first; if PortAudio rejects it (the Jieli
        wireless mic is 48k-only, the laptop's DMIC16kHz is 16k-only),
        falls back to the device's reported default. Updates cfg in place
        so the WAV writer and the InputStream agree on the rate.
        """
        try:
            import sounddevice as sd
        except Exception:
            return self.cfg.sample_rate
        idx = self.resolved_device_index()
        try:
            sd.check_input_settings(
                device=idx,
                samplerate=self.cfg.sample_rate,
                channels=self.cfg.channels,
                dtype=self.cfg.dtype,
            )
            return self.cfg.sample_rate
        except Exception:
            pass
        try:
            info = sd.query_devices(idx) if idx is not None else sd.query_devices(kind="input")
            fallback = int(round(info["default_samplerate"]))
            self.cfg.sample_rate = fallback
            return fallback
        except Exception:
            return self.cfg.sample_rate

    def probe(self) -> bool:
        """Open + close the stream once to confirm the device works."""
        try:
            import sounddevice as sd
            with sd.InputStream(
                device=self.resolved_device_index(),
                samplerate=self.negotiate_samplerate(),
                channels=self.cfg.channels,
                dtype=self.cfg.dtype,
                blocksize=self.cfg.blocksize,
            ):
                pass
            return True
        except Exception as e:
            self.error = str(e)
            return False

    def level(self) -> float:
        with self._level_lock:
            return self._level

    # -------- record --------

    def start(self) -> None:
        import sounddevice as sd
        import soundfile as sf

        # Negotiate before opening anything so the WAV and the InputStream
        # are guaranteed to agree on the sample rate.
        self.negotiate_samplerate()

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._wav = sf.SoundFile(
            str(self.out_dir / "audio.wav"),
            mode="w",
            samplerate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            subtype="PCM_16",
        )
        self._csv_fh = open(self.out_dir / "audio.csv", "w", newline="")
        self._csv = csv.writer(self._csv_fh)
        self._csv.writerow(
            ["block_index", "t_unix", "samples", "rms_norm", "peak_norm"]
        )
        self._block_index = 0

        # Disk writer runs on a worker thread so the PortAudio callback never
        # blocks on IO.
        self._writer_thread = threading.Thread(
            target=self._drain, name="audio-writer", daemon=True
        )
        self._writer_thread.start()

        self._stream = sd.InputStream(
            device=self.resolved_device_index(),
            samplerate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            dtype=self.cfg.dtype,
            blocksize=self.cfg.blocksize,
            callback=self._cb,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        # Tell drainer to exit and flush.
        self._q.put(None)
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=3.0)
            self._writer_thread = None
        if self._wav is not None:
            self._wav.close()
            self._wav = None
        if self._csv_fh is not None:
            self._csv_fh.close()
            self._csv_fh = None
            self._csv = None

    # -------- internals --------

    def _cb(self, indata, frames, time_info, status):
        if status:
            self.error = str(status)
        gain = float(self.cfg.digital_gain)
        if gain != 1.0:
            x = indata.astype(np.float32) * gain
            np.clip(x, -32768.0, 32767.0, out=x)
            block = x.astype(np.int16)
        else:
            block = indata.copy()
        # Level on a downsampled copy — keeps the PA thread cheap.
        sample = block[::4].astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(sample * sample) + 1e-12))
        with self._level_lock:
            # Smooth a touch so the meter doesn't strobe.
            self._level = 0.6 * self._level + 0.4 * min(1.0, rms * 4.0)
        try:
            self._q.put_nowait((block, now()))
        except queue.Full:
            # Drop a block rather than block PortAudio. Should be rare.
            pass

    def _drain(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            block, t = item
            if self._wav is None or self._csv is None:
                continue
            self._wav.write(block)
            f32 = block.astype(np.float32) / 32768.0
            rms_norm = float(np.sqrt(np.mean(f32 * f32) + 1e-12))
            peak_norm = float(np.max(np.abs(block.astype(np.float32)))) / 32768.0
            self._csv.writerow([
                self._block_index,
                f"{t:.6f}",
                len(block),
                f"{rms_norm:.6f}",
                f"{peak_norm:.6f}",
            ])
            self._block_index += 1
