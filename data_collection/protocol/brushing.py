"""Brushing-protocol state machine.

Walks through `ProtocolConfig.regions` one at a time, holding each for
`seconds_per_region`. The UI ticks `update()` ~10 Hz on a QTimer; on
each tick this returns the current prompt, the seconds remaining for
the active region, and a flag when a region transition just happened
(so the UI can also tell `Session.begin_segment(...)`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import ProtocolConfig
from ..utils.clock import monotonic_now


@dataclass
class ProtocolTick:
    label: str                  # current region prompt
    region_index: int           # 0-based
    region_total: int
    seconds_remaining: float    # in this region
    total_remaining: float      # across the whole session
    transitioned: bool          # True on the tick that advanced regions
    finished: bool              # True once last region elapsed


class BrushingProtocol:
    def __init__(self, cfg: ProtocolConfig) -> None:
        self.cfg = cfg
        self._region_idx = -1
        self._region_started_at: Optional[float] = None
        self._started_at: Optional[float] = None
        self._finished = False

    def start(self) -> ProtocolTick:
        self._started_at = monotonic_now()
        self._region_idx = 0
        self._region_started_at = self._started_at
        self._finished = False
        return self._tick(transitioned=True)

    def update(self) -> ProtocolTick:
        if self._finished or self._started_at is None:
            return self._tick(transitioned=False)
        elapsed = monotonic_now() - self._region_started_at  # type: ignore[arg-type]
        if elapsed >= self.cfg.seconds_per_region:
            # Advance one region per call — even if multiple windows have
            # elapsed (e.g. UI tick was delayed). This keeps segment labels
            # contiguous instead of skipping any.
            self._region_idx += 1
            self._region_started_at = monotonic_now()
            if self._region_idx >= len(self.cfg.regions):
                self._finished = True
                self._region_idx = len(self.cfg.regions) - 1
                return self._tick(transitioned=False)
            return self._tick(transitioned=True)
        return self._tick(transitioned=False)

    def stop(self) -> None:
        self._finished = True

    # -------- helpers --------

    def total_seconds(self) -> float:
        return len(self.cfg.regions) * self.cfg.seconds_per_region

    def _tick(self, transitioned: bool) -> ProtocolTick:
        if self._started_at is None:
            return ProtocolTick(
                label="(not started)", region_index=0,
                region_total=len(self.cfg.regions),
                seconds_remaining=self.cfg.seconds_per_region,
                total_remaining=self.total_seconds(),
                transitioned=False, finished=False,
            )
        elapsed_total = monotonic_now() - self._started_at
        total_remaining = max(0.0, self.total_seconds() - elapsed_total)
        if self._finished:
            return ProtocolTick(
                label="Done — please return the IMU to the charger.",
                region_index=self._region_idx,
                region_total=len(self.cfg.regions),
                seconds_remaining=0.0,
                total_remaining=0.0,
                transitioned=False, finished=True,
            )
        in_region = monotonic_now() - (self._region_started_at or monotonic_now())
        return ProtocolTick(
            label=self.cfg.regions[self._region_idx],
            region_index=self._region_idx,
            region_total=len(self.cfg.regions),
            seconds_remaining=max(0.0, self.cfg.seconds_per_region - in_region),
            total_remaining=total_remaining,
            transitioned=transitioned,
            finished=False,
        )
