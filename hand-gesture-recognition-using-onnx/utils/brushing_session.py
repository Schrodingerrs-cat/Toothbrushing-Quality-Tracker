"""
utils/brushing_session.py
=========================
ADA-standard toothbrushing quality monitor.

Tracks coverage, per-zone duration, total duration, motion quality,
and emits plain-English fault messages written to a rolling log.
Produces a JSON session report when the session ends.

ADA minimums enforced
---------------------
- Total brushing time  : 120 s
- Per-zone dwell time  : 10 s  (6 zones × 10 s = 60 s minimum coverage)
- Preferred motion     : 'circular' or 'vertical_stroke'
  (horizontal_scrub is flagged as a technique fault)
- All 6 zones must be visited at least once

Zones
-----
Six canonical zones (jaw × side):
  upper_front   upper_left_molars   upper_right_molars
  lower_front   lower_left_molars   lower_right_molars
'neutral' jaw is ignored for coverage; it counts toward total time.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# ADA constants (all times in seconds)
# ---------------------------------------------------------------------------
ADA_TOTAL_MIN_S:     float = 120.0   # 2 minutes total
ADA_ZONE_MIN_S:      float = 10.0    # 10 s per zone
BAD_MOTION_LABEL:    str   = "horizontal_scrub"
IDLE_TIMEOUT_S:      float = 3.0     # seconds without a hand → end session
CANONICAL_ZONES = [
    ("upper", "front"),
    ("upper", "left_molars"),
    ("upper", "right_molars"),
    ("lower", "front"),
    ("lower", "left_molars"),
    ("lower", "right_molars"),
]

# ---------------------------------------------------------------------------
# Fault log entry
# ---------------------------------------------------------------------------
@dataclass
class FaultEntry:
    timestamp: float          # session-relative seconds
    fault_type: str           # e.g. "skipping_zone", "bad_motion", "rushing"
    message: str              # plain-English description


# ---------------------------------------------------------------------------
# Main session class
# ---------------------------------------------------------------------------
class BrushingSession:
    """
    Lifecycle
    ---------
    session = BrushingSession()
    # per frame with a detected hand:
    session.update(zone=(jaw, side), motion=motion_label)
    # when done:
    report = session.end()
    """

    def __init__(self, log_dir: str = "logs") -> None:
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)

        self._start_time: float = time.monotonic()
        self._last_update_time: float = self._start_time
        self._ended: bool = False
        # Active brushing time only (paused when hand still / no brush)
        self._effective_elapsed_s: float = 0.0

        # Per-zone accumulated dwell time (seconds)
        self._zone_time: Dict[Tuple[str, str], float] = defaultdict(float)

        # Per-zone motion quality counters  {zone: {label: count}}
        self._zone_motion: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Overall motion counters
        self._motion_counts: Dict[str, int] = defaultdict(int)

        # Fault log (rolling, written every update)
        self._faults: List[FaultEntry] = []

        # Suppress duplicate fault messages for the same zone within a window
        self._last_fault_time: Dict[str, float] = {}
        self._fault_cooldown: float = 8.0   # seconds between same-type faults

        # Track which zone is "active" and when we entered it
        self._current_zone: Optional[Tuple[str, str]] = None
        self._zone_entry_time: float = self._start_time

        # HUD state — updated every frame, read by draw_hud()
        self.hud: HUDState = HUDState()

    # ------------------------------------------------------------------
    # Per-frame update (call once per detected hand, per frame)
    # ------------------------------------------------------------------
    def update(
        self,
        zone: Tuple[str, str, str],   # (jaw, side, surface) from classify_tooth_zone
        motion: str,                   # from BrushingMotionClassifier.classify()
        *,
        timer_active: bool = True,
        pause_reason: str = "",
    ) -> None:
        if self._ended:
            return

        now = time.monotonic()
        dt = now - self._last_update_time
        self._last_update_time = now

        jaw, side, surface = zone
        if timer_active:
            self._effective_elapsed_s += dt
        elapsed = self._effective_elapsed_s

        # Only count canonical zones (ignore 'neutral' jaw) while timer runs
        if timer_active:
            canonical = (jaw, side)
            if jaw in ("upper", "lower"):
                self._zone_time[canonical] += dt
                self._zone_motion[canonical][motion] += 1
            self._motion_counts[motion] += 1

            # --- Fault detection ---
            self._check_bad_motion(motion, canonical, elapsed)
            self._check_skipping(elapsed)
            self._check_rushing(elapsed)

        # --- Update HUD ---
        self._refresh_hud(elapsed, timer_active, pause_reason)

    def keepalive(self) -> None:
        """Advance the clock without counting brushing time (no hand visible)."""
        if self._ended:
            return
        self._last_update_time = time.monotonic()

    def end(self) -> dict:
        """
        Finalise the session. Returns the report dict and writes it to disk.
        Call when: hand disappears for IDLE_TIMEOUT_S, or user presses ESC.
        """
        if self._ended:
            return {}
        self._ended = True

        total_s = self._effective_elapsed_s
        report = self._build_report(total_s)

        # Write JSON log
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self._log_dir / f"session_{ts}.json"
        path.write_text(json.dumps(report, indent=2))

        # Write human-readable fault log
        fault_path = self._log_dir / f"faults_{ts}.txt"
        lines = [f"Brushing session — {time.strftime('%Y-%m-%d %H:%M:%S')}\n"]
        if not report["faults"]:
            lines.append("  No faults recorded. Great brushing!\n")
        else:
            for f in report["faults"]:
                lines.append(f"  [{f['timestamp']:5.1f}s] [{f['fault_type']}] {f['message']}\n")
        fault_path.write_text("".join(lines))

        return report

    # ------------------------------------------------------------------
    # HUD accessor (call from draw_hud every frame)
    # ------------------------------------------------------------------
    def get_hud(self) -> "HUDState":
        return self.hud

    # ------------------------------------------------------------------
    # Live fault queue — pop the latest for on-screen alert
    # ------------------------------------------------------------------
    def pop_latest_fault(self) -> Optional[str]:
        """Return the most recent fault message, or None."""
        if self._faults:
            return self._faults[-1].message
        return None

    # ------------------------------------------------------------------
    # Internal: fault checks
    # ------------------------------------------------------------------
    def _check_bad_motion(
        self, motion: str, zone: Tuple[str, str], elapsed: float
    ) -> None:
        if motion != BAD_MOTION_LABEL:
            return
        key = f"bad_motion_{zone}"
        if self._cooldown_ok(key, elapsed):
            self._log_fault(
                elapsed,
                "bad_motion",
                f"Use gentle circular or vertical strokes — "
                f"horizontal scrubbing on {zone[0]} {zone[1]} wears enamel.",
            )

    def _check_skipping(self, elapsed: float) -> None:
        """Flag a zone that has been untouched for too long mid-session."""
        if elapsed < 30.0:
            return   # give them time to start
        for jaw, side in CANONICAL_ZONES:
            dwell = self._zone_time.get((jaw, side), 0.0)
            if dwell == 0.0:
                key = f"skipping_{jaw}_{side}"
                if self._cooldown_ok(key, elapsed):
                    self._log_fault(
                        elapsed,
                        "skipping_zone",
                        f"Haven't touched {jaw} {side} yet — "
                        f"don't forget that area.",
                    )

    def _check_rushing(self, elapsed: float) -> None:
        """Warn if the user seems about to stop before 2 minutes."""
        # Heuristic: if > 90 s elapsed and several zones still under 5 s
        if elapsed < 90.0:
            return
        under = [
            f"{j} {s}"
            for j, s in CANONICAL_ZONES
            if self._zone_time.get((j, s), 0.0) < 5.0
        ]
        if under:
            key = "rushing"
            if self._cooldown_ok(key, elapsed):
                self._log_fault(
                    elapsed,
                    "rushing",
                    f"Running low on time — still need more coverage on: "
                    + ", ".join(under) + ".",
                )

    # ------------------------------------------------------------------
    # Internal: helpers
    # ------------------------------------------------------------------
    def _cooldown_ok(self, key: str, elapsed: float) -> bool:
        last = self._last_fault_time.get(key, -999.0)
        if elapsed - last >= self._fault_cooldown:
            self._last_fault_time[key] = elapsed
            return True
        return False

    def _log_fault(self, elapsed: float, fault_type: str, message: str) -> None:
        self._faults.append(FaultEntry(elapsed, fault_type, message))

    def _refresh_hud(
        self,
        elapsed: float,
        timer_active: bool = True,
        pause_reason: str = "",
    ) -> None:
        h = self.hud
        h.elapsed_s         = elapsed
        h.total_target_s    = ADA_TOTAL_MIN_S
        h.zone_time         = dict(self._zone_time)
        h.zone_target_s     = ADA_ZONE_MIN_S
        h.motion_counts     = dict(self._motion_counts)
        h.latest_fault      = self._faults[-1].message if self._faults else ""
        h.latest_fault_age  = (
            elapsed - self._faults[-1].timestamp if self._faults else 999.0
        )
        h.zones_complete    = [
            (j, s) for j, s in CANONICAL_ZONES
            if self._zone_time.get((j, s), 0.0) >= ADA_ZONE_MIN_S
        ]
        h.zones_visited     = [
            (j, s) for j, s in CANONICAL_ZONES
            if self._zone_time.get((j, s), 0.0) > 0.0
        ]
        h.timer_paused      = not timer_active
        h.pause_reason      = pause_reason if not timer_active else ""

    def _build_report(self, total_s: float) -> dict:
        zone_results = {}
        for jaw, side in CANONICAL_ZONES:
            dwell   = self._zone_time.get((jaw, side), 0.0)
            motions = dict(self._zone_motion.get((jaw, side), {}))
            dominant = max(motions, key=motions.get) if motions else "none"
            zone_results[f"{jaw}_{side}"] = {
                "dwell_s":         round(dwell, 1),
                "met_target":      dwell >= ADA_ZONE_MIN_S,
                "dominant_motion": dominant,
                "technique_ok":    dominant != BAD_MOTION_LABEL,
            }

        missed = [
            f"{j} {s}"
            for j, s in CANONICAL_ZONES
            if self._zone_time.get((j, s), 0.0) < ADA_ZONE_MIN_S
        ]
        total_motion = dict(self._motion_counts)
        dominant_overall = max(total_motion, key=total_motion.get) if total_motion else "none"
        scrub_ratio = (
            total_motion.get(BAD_MOTION_LABEL, 0) / max(sum(total_motion.values()), 1)
        )

        passed = (
            total_s >= ADA_TOTAL_MIN_S
            and len(missed) == 0
            and scrub_ratio < 0.3
        )

        return {
            "session_date":        time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_s":    round(total_s, 1),
            "ada_total_met":       total_s >= ADA_TOTAL_MIN_S,
            "all_zones_met":       len(missed) == 0,
            "zones_under_target":  missed,
            "dominant_motion":     dominant_overall,
            "scrub_ratio":         round(scrub_ratio, 3),
            "technique_ok":        scrub_ratio < 0.3,
            "overall_pass":        passed,
            "zones":               zone_results,
            "faults": [
                {
                    "timestamp":  round(f.timestamp, 1),
                    "fault_type": f.fault_type,
                    "message":    f.message,
                }
                for f in self._faults
            ],
        }

    # Convenience: session elapsed seconds (active brushing only)
    @property
    def elapsed(self) -> float:
        return self._effective_elapsed_s


# ---------------------------------------------------------------------------
# HUD state (plain dataclass, read by the drawing function)
# ---------------------------------------------------------------------------
@dataclass
class HUDState:
    elapsed_s:        float = 0.0
    total_target_s:   float = ADA_TOTAL_MIN_S
    zone_time:        Dict   = field(default_factory=dict)
    zone_target_s:    float  = ADA_ZONE_MIN_S
    motion_counts:    Dict   = field(default_factory=dict)
    latest_fault:     str    = ""
    latest_fault_age: float  = 999.0
    zones_complete:   List   = field(default_factory=list)
    zones_visited:    List   = field(default_factory=list)
    timer_paused:     bool   = False
    pause_reason:     str    = ""