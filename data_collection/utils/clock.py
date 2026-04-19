"""Unified timestamping for cross-modality alignment.

All recorders call `now()` to stamp samples. We use `time.time()` (Unix
epoch, seconds, float) so post-processing can align streams without
knowing about per-process monotonic clocks. `monotonic_now()` is exposed
for duration measurements that must not jump if the wall clock is
adjusted mid-session.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone


def now() -> float:
    """Wall-clock seconds since Unix epoch (UTC)."""
    return time.time()


def monotonic_now() -> float:
    """Monotonic seconds since an arbitrary start (use for durations)."""
    return time.monotonic()


def iso_now() -> str:
    """ISO-8601 UTC timestamp (good for filenames / metadata)."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def session_stamp() -> str:
    """Filename-safe local timestamp, e.g. 20260418_143012."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
