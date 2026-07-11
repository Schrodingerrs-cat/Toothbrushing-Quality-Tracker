"""Central configuration for the multimodal data-collection prototype.

Keep this small and declarative — anything that changes per-deployment
(camera index, sample rates, output path) lives here so the UI and the
acquisition workers stay clean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
PI_DEPLOY = REPO_ROOT / "pi_deploy"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "data_collection" / "sessions"


@dataclass
class VideoConfig:
    # Prefer device_name (substring, case-insensitive) — index is unstable
    # across replug events because /dev/videoN numbering reflects probe order.
    device_name: str | None = None
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    codec: str = "mp4v"           # widely available; XVID also fine
    flip_horizontal: bool = True   # mirror, matches pi_deploy default


@dataclass
class AudioConfig:
    # Prefer device_name (substring, case-insensitive) — sounddevice/ALSA
    # indices shift whenever a USB audio device is plugged or unplugged.
    device_name: str | None = None
    device_index: int | None = None  # None = system default
    sample_rate: int = 16000
    channels: int = 1
    blocksize: int = 1024
    dtype: str = "int16"
    # Linear gain applied in software before writing WAV (and before the VU
    # meter). Helps quiet sources (e.g. brushing) without OS mixer tweaks;
    # loud taps may clip — reduce gain or enable ALSA capture volume instead.
    digital_gain: float = 8.0


@dataclass
class ImuConfig:
    # MbientLab MetaMotion S settings, in firmware sensor-fusion mode.
    # Leave mac_address None to scan; set it once known to skip scanning.
    #
    # Fusion mode picks which physical sensors the on-chip BSX engine
    # fuses into the quaternion output:
    #
    #   NDOF     accel + gyro + mag.   Drift-free yaw via magnetometer.
    #            Mag needs ~10-30 s of motion to self-calibrate; before
    #            then yaw is fine but absolute heading drifts.
    #   IMU_PLUS accel + gyro only.    No mag means yaw still drifts,
    #            but much slower than raw gz-integration.
    #   COMPASS  accel + mag.          Magnetic heading without gyro.
    #   M4G      accel + mag (fast).   Lower-power compass variant.
    #
    # NDOF is the default for wrist-pose collection.
    mac_address: str | None = None
    scan_seconds: float = 8.0
    fusion_mode: str = "NDOF"
    accel_range_g: float = 8.0        # 2 / 4 / 8 / 16 g
    gyro_range_dps: int = 1000        # 250 / 500 / 1000 / 2000 dps

    # After BLE connect returns, bluez is still finishing background work
    # (MTU exchange, encryption, CCC writes). Issuing sensor_fusion config
    # commands immediately triggers an internal retry in warble that opens
    # a second L2CAP socket → kernel rejects with EBUSY. A short settle
    # wait is the standard MetaWear example pattern; 1.5 s is the value
    # Mbient's own samples use.
    post_connect_delay_s: float = 1.5


@dataclass
class AnglesConfig:
    # Hand-pose pipeline (reuses pi_deploy ONNX models).
    palm_model: Path = PI_DEPLOY / "model" / "palm_detection" / "palm_detection_full_inf_post_192x192.onnx"
    landmark_model: Path = PI_DEPLOY / "model" / "hand_landmark" / "hand_landmark_sparse_Nx3x224x224.onnx"
    detection_confidence: float = 0.6
    palm_every_n: int = 5            # rerun palm detection every N frames
    save_keypoints: bool = True      # dump 21x3 per frame; --no-keypoints disables


# Canonical 4-quadrant labels. Keep in sync with ui.labeled_session and
# any post-processing scripts that expect these as ground-truth labels.
QUADRANTS: tuple[tuple[str, str], ...] = (
    ("upper_left",  "Upper Left"),
    ("upper_right", "Upper Right"),
    ("lower_left",  "Lower Left"),
    ("lower_right", "Lower Right"),
)


# Optional negative-activity phase. After all four quadrants are
# completed in a session, the UI offers these as labeled "what else
# might happen in a bathroom" recordings. For the brushing-gate task
# they all roll up to `not_brushing`; the activity-specific labels are
# preserved in segments.csv so future human-activity-recognition work
# can use the same data without re-collection.
NEGATIVE_ACTIVITIES: tuple[tuple[str, str], ...] = (
    ("drinking_water", "Drinking water"),
    ("washing_face",   "Washing face"),
    ("combing_hair",   "Combing hair"),
)


@dataclass
class ProtocolConfig:
    # Default brushing window length per quadrant. The user controls the
    # order; they can repeat a quadrant or stop early.
    # 30 s × 4 quadrants = 2 min — matches the ADA guideline.
    seconds_per_region: float = 30.0
    countdown_seconds: int = 3      # 3-2-1 lead-in before each window


@dataclass
class PrivacyConfig:
    eye_blur_default: bool = False   # opt-in per session
    blur_kernel: int = 35            # odd; larger = stronger blur


@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    angles: AnglesConfig = field(default_factory=AnglesConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    output_root: Path = DEFAULT_OUTPUT_ROOT
