"""Per-session folder + metadata.json.

A `Session` owns the output directory and the `metadata.json` lifecycle
(written at session end with start time, end time, recorded duration,
device info, and the list of brushing-segment labels). It also writes
`segments.csv` incrementally so a crashed run still has labels.
"""

from __future__ import annotations

import csv
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..config import AppConfig, QUADRANTS
from ..utils.clock import iso_now, now, session_stamp


def _safe_pid(pid: str) -> str:
    """Reduce participant id to filename-safe alphanumerics + underscore."""
    keep = "".join(c if c.isalnum() or c in "-_" else "_" for c in pid.strip())
    return keep or "anon"


@dataclass
class Segment:
    label: str
    t_start: float
    t_end: Optional[float] = None


@dataclass
class Session:
    root: Path
    participant_id: str
    cfg: AppConfig
    eye_blur: bool = False
    consent_text: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    segments: list[Segment] = field(default_factory=list)
    _seg_csv = None
    _seg_fh = None
    notes: str = ""
    # Maps quadrant key -> (row, col) in the picker grid for THIS session.
    # Randomized per session so habit-based pick order can't leak into labels.
    tile_layout: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Same idea for the post-brushing negative-activity phase.
    activity_layout: dict[str, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def create(cls, cfg: AppConfig, participant_id: str, eye_blur: bool,
               consent_text: str = "") -> "Session":
        stamp = session_stamp()
        folder = cfg.output_root / f"{_safe_pid(participant_id)}_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        sess = cls(
            root=folder,
            participant_id=_safe_pid(participant_id),
            cfg=cfg,
            eye_blur=eye_blur,
            consent_text=consent_text,
            t_start=now(),
        )
        sess._open_segments_csv()
        return sess

    def _open_segments_csv(self) -> None:
        self._seg_fh = open(self.root / "segments.csv", "w", newline="")
        self._seg_csv = csv.writer(self._seg_fh)
        self._seg_csv.writerow(["t_unix_start", "t_unix_end", "label"])

    # -------- protocol-driven labels --------

    def begin_segment(self, label: str) -> None:
        # Close any open segment first.
        if self.segments and self.segments[-1].t_end is None:
            self.end_segment()
        self.segments.append(Segment(label=label, t_start=now()))

    def end_segment(self) -> None:
        if not self.segments or self.segments[-1].t_end is not None:
            return
        seg = self.segments[-1]
        seg.t_end = now()
        if self._seg_csv is not None:
            self._seg_csv.writerow([f"{seg.t_start:.6f}",
                                    f"{seg.t_end:.6f}", seg.label])
            self._seg_fh.flush()

    # -------- finalize --------

    def finalize(self, devices: dict, durations: dict) -> Path:
        if self.segments and self.segments[-1].t_end is None:
            self.end_segment()
        if self._seg_fh is not None:
            self._seg_fh.close()
            self._seg_fh = None

        self.t_end = now()
        meta = {
            "participant_id": self.participant_id,
            "iso_start": iso_now(),
            "t_unix_start": self.t_start,
            "t_unix_end": self.t_end,
            "duration_s": self.t_end - self.t_start,
            "eye_blur": self.eye_blur,
            "consent_text": self.consent_text,
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "python": platform.python_version(),
                "node": platform.node(),
            },
            "devices": devices,
            "durations": durations,
            "config": _config_summary(self.cfg),
            "segments": [
                {"label": s.label, "t_unix_start": s.t_start,
                 "t_unix_end": s.t_end} for s in self.segments
            ],
            "tile_layout": {k: list(v) for k, v in self.tile_layout.items()},
            "activity_layout": {k: list(v) for k, v in self.activity_layout.items()},
            "notes": self.notes,
        }
        meta_path = self.root / "metadata.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        return meta_path


def _config_summary(cfg: AppConfig) -> dict:
    """Pull only the values worth recording — keeps metadata.json readable."""
    return {
        "video": {"width": cfg.video.width, "height": cfg.video.height,
                  "fps": cfg.video.fps, "codec": cfg.video.codec},
        "audio": {"sample_rate": cfg.audio.sample_rate,
                  "channels": cfg.audio.channels, "dtype": cfg.audio.dtype,
                  "digital_gain": cfg.audio.digital_gain},
        "imu": {"fusion_mode": cfg.imu.fusion_mode,
                "accel_range_g": cfg.imu.accel_range_g,
                "gyro_range_dps": cfg.imu.gyro_range_dps,
                "mac": cfg.imu.mac_address,
                "streams": ["quat", "euler", "linacc", "gravity",
                            "accel", "gyro", "mag"]},
        "angles": {"detection_confidence": cfg.angles.detection_confidence,
                   "palm_every_n": cfg.angles.palm_every_n,
                   "save_keypoints": cfg.angles.save_keypoints},
        "protocol": {"seconds_per_region": cfg.protocol.seconds_per_region,
                     "countdown_seconds": cfg.protocol.countdown_seconds,
                     "quadrants": [k for k, _ in QUADRANTS]},
    }
