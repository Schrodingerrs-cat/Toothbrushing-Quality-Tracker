"""Persist last-used device selections so the app can launch flag-free.

Three independent caches live under $XDG_CACHE_HOME/data_collection/
(or ~/.cache/data_collection/ on stock Linux):

  imu_mac.txt          MetaMotion S BLE MAC, written after a successful scan
  video_device.txt     v4l2 camera name (substring), written when the user picks one
  audio_device.txt     PortAudio mic name (substring), written when the user picks one

Each is a one-line text file so the user can `cat`/`rm` them without
needing a parser. All operations are best-effort — a read-only cache
dir or a corrupt file just means we fall through to the default flow
(scan / no device pinned), never a crash.

Why three files instead of one JSON: keeps the cache human-debuggable
from the shell, and a partial write of one cache doesn't risk wiping
the others.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "data_collection"


def _read(name: str) -> Optional[str]:
    try:
        text = (_cache_dir() / name).read_text().strip()
        return text or None
    except FileNotFoundError:
        return None
    except Exception:
        return None


def _write(name: str, value: str) -> None:
    p = _cache_dir() / name
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
    except Exception:
        pass


def _clear(name: str) -> None:
    try:
        (_cache_dir() / name).unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


# IMU MAC ---------------------------------------------------------------

def load_imu_mac() -> Optional[str]:
    return _read("imu_mac.txt")


def save_imu_mac(mac: str) -> None:
    _write("imu_mac.txt", mac)


def clear_imu_mac() -> None:
    _clear("imu_mac.txt")


# Video device name -----------------------------------------------------

def load_video_name() -> Optional[str]:
    return _read("video_device.txt")


def save_video_name(name: Optional[str]) -> None:
    if name:
        _write("video_device.txt", name)
    else:
        _clear("video_device.txt")


# Audio device name -----------------------------------------------------

def load_audio_name() -> Optional[str]:
    return _read("audio_device.txt")


def save_audio_name(name: Optional[str]) -> None:
    if name:
        _write("audio_device.txt", name)
    else:
        _clear("audio_device.txt")
