"""MbientLab MetaMotion S → CSVs via BLE, in firmware sensor-fusion mode.

The puck has accelerometer + gyroscope + magnetometer on one chip, and
ships with a Bosch BSX fusion algorithm in firmware that combines all
three into a drift-free 3D orientation (quaternion). We use the
`mbl_mw_sensor_fusion_*` API instead of reading raw sensors so the
quaternion you see in the UI matches what gets logged.

Streams written per session, one CSV each, all sharing `t_unix`:

  imu_quat.csv       qw, qx, qy, qz                       (true 3D pose)
  imu_euler.csv      heading_deg, pitch_deg, roll_deg     (human-readable)
  imu_linacc.csv     ax_g, ay_g, az_g                     (gravity removed)
  imu_gravity.csv    gx_g, gy_g, gz_g                     (gravity alone)
  imu_accel.csv      ax_g, ay_g, az_g                     (bias-corrected raw)
  imu_gyro.csv       gx_dps, gy_dps, gz_dps               (bias-corrected raw)
  imu_mag.csv        mx_uT, my_uT, mz_uT                  (bias-corrected raw)

Post-proc joins on t_unix. Splitting the streams keeps each CSV narrow
and avoids the wide-sparse-row pattern that gets unreadable at 7
streams.

Critical SDK gotchas (each costs an evening if you skip it):

  * Keep Python references to FnVoid_VoidP_DataP callbacks alive for
    the lifetime of the subscription. The C side calls back into them
    by raw pointer; if GC frees the wrapper, the next BLE notification
    segfaults the process.
  * In NDOF mode, do NOT also configure accel/gyro/mag via their raw
    APIs. The fusion engine owns those samplers — setting ODR or range
    on top fights the fusion config and silently breaks calibration.
    Use `mbl_mw_sensor_fusion_set_acc_range` / `_set_gyro_range`
    instead.
  * Tear down in reverse order: stop fusion → unsubscribe each signal
    → disconnect. Skipping unsubscribe leaves the puck streaming after
    the next reconnect and burns its battery.
  * Magnetometer calibration is online; converges within ~10-30 s of
    everyday motion if the puck isn't sitting still. The fusion's
    quaternion output is usable immediately but yaw won't be
    drift-corrected until mag calibration locks. We log calibration
    accuracy alongside the quaternion so post-proc can ignore early
    samples if needed.

Graceful degradation: if `metawear` isn't installed or no device is
found, `available()` returns False and the rest of the pipeline
carries on without IMU data.
"""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path
from typing import Optional

from ..config import ImuConfig
from ..utils.clock import now
from ..utils.device_cache import (
    clear_imu_mac, load_imu_mac, save_imu_mac,
)


_IMPORT_ERROR: Optional[str] = None


# Backwards-compat alias — earlier code used load_cached_imu_mac().
load_cached_imu_mac = load_imu_mac


# Stream names → CSV header columns (after the common t_unix, epoch_ms).
_STREAM_COLUMNS: dict[str, tuple[str, ...]] = {
    "quat":    ("qw", "qx", "qy", "qz", "accuracy"),
    "euler":   ("heading_deg", "pitch_deg", "roll_deg", "yaw_deg"),
    "linacc":  ("ax_g", "ay_g", "az_g"),
    "gravity": ("gx_g", "gy_g", "gz_g"),
    "accel":   ("ax_g", "ay_g", "az_g"),
    "gyro":    ("gx_dps", "gy_dps", "gz_dps"),
    "mag":     ("mx_uT", "my_uT", "mz_uT"),
}


def _try_import():
    global _IMPORT_ERROR
    try:
        from mbientlab.metawear import MetaWear, libmetawear, parse_value  # type: ignore
        from mbientlab.metawear.cbindings import (  # type: ignore
            FnVoid_VoidP_DataP,
            SensorFusionMode,
            SensorFusionData,
            SensorFusionAccRange,
            SensorFusionGyroRange,
        )
        from mbientlab.warble import BleScanner  # type: ignore
        return {
            "MetaWear": MetaWear,
            "libmetawear": libmetawear,
            "parse_value": parse_value,
            "FnVoid_VoidP_DataP": FnVoid_VoidP_DataP,
            "SensorFusionMode": SensorFusionMode,
            "SensorFusionData": SensorFusionData,
            "SensorFusionAccRange": SensorFusionAccRange,
            "SensorFusionGyroRange": SensorFusionGyroRange,
            "BleScanner": BleScanner,
        }
    except Exception as e:
        _IMPORT_ERROR = f"{type(e).__name__}: {e}"
        return None


def _find_enum_attr(enum_cls, suffixes: tuple[str, ...], label: str):
    """Find an enum attribute whose name ends with one of the given suffixes.

    Different versions of the `metawear` Python bindings expose the
    SensorFusion enums under different naming conventions — `AR_8G`,
    `_8G`, `ACC_RANGE_8G`, etc. Rather than hard-code one, we look up
    by suffix so any of them works.

    If nothing matches, raise with the full attribute list so the next
    SDK version's new spelling is obvious in the traceback.
    """
    attrs = [a for a in dir(enum_cls) if not a.startswith("__")]
    for suffix in suffixes:
        for a in attrs:
            if a.endswith(suffix):
                return getattr(enum_cls, a)
    raise AttributeError(
        f"No attribute on {enum_cls.__name__} matches any of {suffixes!r} "
        f"(looking for {label}). Available: {attrs!r}"
    )


def _resolve_fusion_mode(sdk, name: str):
    """Map a config string ("NDOF", "IMU_PLUS", ...) to the enum value."""
    SF = sdk["SensorFusionMode"]
    name = name.upper()
    # IMU_PLUS lives under several spellings in different SDK versions.
    aliases = {
        "NDOF":     ("NDOF",),
        "IMU_PLUS": ("IMU_PLUS", "IMUPLUS", "IMU"),
        "COMPASS":  ("COMPASS",),
        "M4G":      ("M4G",),
    }
    suffixes = aliases.get(name, (name,))
    return _find_enum_attr(SF, suffixes, label=f"fusion mode {name}")


def _resolve_acc_range(sdk, r_g: float):
    """Closest available accel-range bucket. Fusion supports 2/4/8/16 g."""
    AR = sdk["SensorFusionAccRange"]
    bound = next((b for b in (2, 4, 8, 16) if r_g <= b), 16)
    # Match `_8G`, `AR_8G`, `ACC_RANGE_8G`, etc. — anything ending in "8G".
    return _find_enum_attr(AR, (f"_{bound}G", f"{bound}G"),
                           label=f"acc range {bound}g")


def _resolve_gyro_range(sdk, r_dps: float):
    """Closest available gyro-range bucket. Fusion supports 250/500/1000/2000 dps."""
    GR = sdk["SensorFusionGyroRange"]
    bound = next((b for b in (250, 500, 1000, 2000) if r_dps <= b), 2000)
    return _find_enum_attr(GR, (f"_{bound}DPS", f"{bound}DPS"),
                           label=f"gyro range {bound} dps")


class ImuRecorder:
    def __init__(self, cfg: ImuConfig, out_dir: Path) -> None:
        self.cfg = cfg
        self.out_dir = out_dir
        self.error: Optional[str] = None
        self.connected = False
        self.last_sample_t: float = 0.0
        self.sample_count = 0   # quaternion-stream count (one "pose" per sample)

        self._sdk = _try_import()
        self._device = None
        self._csv_fhs: dict[str, object] = {}
        self._csv_writers: dict[str, csv.writer] = {}
        # Subscribed C-callback wrappers — MUST stay alive (see module docstring).
        self._cb_refs: list = []
        self._disconnect_cb_ref = None
        self._subscribed_signals: list = []
        self._lock = threading.Lock()

        # Latest values for the UI tick.
        self._quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        self._euler: tuple[float, float, float] = (0.0, 0.0, 0.0)  # roll, pitch, yaw deg
        self._accel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._linacc: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._mag_calibration_accuracy: int = 0  # 0=unreliable, 3=high

    # -------- query --------

    def available(self) -> bool:
        return self._sdk is not None

    def latest(self) -> tuple[float, float, float, float, float, float]:
        """Backwards-compat: (ax, ay, az, gx, gy, gz) — corrected accel + gyro.

        The accel/gyro plots still consume this 6-tuple unchanged.
        """
        with self._lock:
            ax, ay, az = self._accel
            gx, gy, gz = self._gyro
            return (ax, ay, az, gx, gy, gz)

    def orientation(self) -> tuple[float, float, float]:
        """Latest (roll, pitch, yaw) in degrees — fusion Euler angles."""
        with self._lock:
            return self._euler

    def quaternion(self) -> tuple[float, float, float, float]:
        """Latest (qw, qx, qy, qz) — true 3D orientation from fusion."""
        with self._lock:
            return self._quat

    def linear_acceleration(self) -> tuple[float, float, float]:
        """Latest gravity-removed accel in g."""
        with self._lock:
            return self._linacc

    def calibration_accuracy(self) -> int:
        """0 = unreliable, 1 = low, 2 = medium, 3 = high. From corrected_mag."""
        with self._lock:
            return self._mag_calibration_accuracy

    def reset_yaw(self) -> None:
        # Fusion's yaw is drift-corrected by mag; resetting it is meaningless
        # and would just put us out of sync with the firmware. No-op kept for
        # API compatibility with old call sites.
        return

    # -------- device check --------

    def scan(self, seconds: Optional[float] = None) -> Optional[str]:
        """Return the MAC of the first MetaWear device seen, or None.

        BleScanner.start()/stop() ride on top of BlueZ's HCI socket. When
        the kernel BLE stack is in a bad state (stuck after a previous
        crash, or held by another app) stop() can throw a C++ IOError
        that bubbles out as std::terminate and aborts the whole process.
        We can't fully prevent that from Python — but we can defend
        against the Python-visible failure modes and let the UI surface
        'no IMU found' instead of crashing.

        Operational fix when this triggers: `sudo systemctl restart
        bluetooth` and pass --imu-mac to skip the scan entirely.
        """
        if not self.available():
            self.error = f"metawear SDK import failed ({_IMPORT_ERROR or 'not installed'})"
            return None
        sdk = self._sdk
        BleScanner = sdk["BleScanner"]
        MetaWear = sdk["MetaWear"]
        found: dict = {}
        evt = threading.Event()

        def handler(result):
            if result.has_service_uuid(MetaWear.GATT_SERVICE):
                found["mac"] = result.mac
                evt.set()

        try:
            BleScanner.set_handler(handler)
            BleScanner.start()
        except Exception as e:
            self.error = (
                f"BLE scan start failed: {e}\n"
                "The kernel Bluetooth adapter may be stuck. Try "
                "`sudo systemctl restart bluetooth` or pass --imu-mac to skip scanning."
            )
            return None
        try:
            evt.wait(timeout=seconds or self.cfg.scan_seconds)
        finally:
            try:
                BleScanner.stop()
            except Exception as e:
                self.error = (
                    f"BLE scan stop failed: {e}\n"
                    "Restart bluetooth (`sudo systemctl restart bluetooth`) "
                    "and pass --imu-mac to avoid future scans."
                )
        mac = found.get("mac")
        if mac:
            save_imu_mac(mac)
        return mac

    def probe(self) -> bool:
        """Connect, disconnect. Used by the device-check button."""
        if not self.available():
            self.error = f"metawear SDK import failed ({_IMPORT_ERROR or 'not installed'})"
            return False
        mac = self.cfg.mac_address or self.scan()
        if mac is None:
            self.error = "no MetaMotion device found in scan window"
            return False
        try:
            sdk = self._sdk
            dev = sdk["MetaWear"](mac)
            dev.connect()
            dev.disconnect()
            self.cfg.mac_address = mac
            return True
        except Exception as e:
            self.error = f"connect failed: {e}"
            return False

    # -------- record --------

    def start(self) -> None:
        if not self.available():
            raise RuntimeError("metawear SDK not installed")
        sdk = self._sdk
        mac = self.cfg.mac_address or self.scan()
        if mac is None:
            raise RuntimeError("no MetaMotion device found")

        # Note: CSV files are intentionally NOT opened here. start() brings
        # the BLE link up and gets fusion streaming in-memory so the UI can
        # show live pose during device-check; the per-callback writers
        # (_make_cb) gracefully no-op when no CSVs are registered. Disk
        # recording is a separate decision — call `begin_recording(out_dir)`
        # when the session actually starts, so device-check streaming
        # doesn't litter the launch directory with stale `imu_*.csv` files.

        MetaWear = sdk["MetaWear"]
        libmw = sdk["libmetawear"]
        parse_value = sdk["parse_value"]
        FnVoid_VoidP_DataP = sdk["FnVoid_VoidP_DataP"]
        SensorFusionData = sdk["SensorFusionData"]

        dev = MetaWear(mac)

        # Mid-session BLE drop detector. Without this, `connected` only
        # flips on explicit stop(), so a session that lost the puck halfway
        # still reports connected=True in metadata. Cross-check with
        # `last_sample_t` / `sample_count` to spot drops.
        def _on_disconnect(status):
            self.connected = False
        dev.on_disconnect = _on_disconnect
        self._disconnect_cb_ref = _on_disconnect

        try:
            dev.connect()
        except Exception:
            try:
                dev.disconnect()
            except Exception:
                pass
            raise
        self._device = dev
        self.connected = True

        # Let bluez finish MTU exchange / encryption / CCC writes before we
        # issue fusion config. See ImuConfig.post_connect_delay_s for why.
        time.sleep(max(0.0, self.cfg.post_connect_delay_s))

        # ----- configure fusion -----
        # In fusion mode the engine drives accel/gyro/mag samplers itself,
        # so we don't call mbl_mw_acc_set_odr etc. — see module docstring.
        # Wrap in try/except so a partial failure (e.g., the puck firmware
        # is on a version that doesn't know one of these calls) tears
        # the BLE link down cleanly instead of leaving warble holding a
        # socket that bluez can't reclaim.
        try:
            mode = _resolve_fusion_mode(sdk, self.cfg.fusion_mode)
            acc_range = _resolve_acc_range(sdk, self.cfg.accel_range_g)
            gyro_range = _resolve_gyro_range(sdk, self.cfg.gyro_range_dps)
            libmw.mbl_mw_sensor_fusion_set_mode(dev.board, mode)
            libmw.mbl_mw_sensor_fusion_set_acc_range(dev.board, acc_range)
            libmw.mbl_mw_sensor_fusion_set_gyro_range(dev.board, gyro_range)
            libmw.mbl_mw_sensor_fusion_write_config(dev.board)

            # ----- subscribe to fusion outputs -----
            stream_signals = (
                ("quat",    SensorFusionData.QUATERNION),
                ("euler",   SensorFusionData.EULER_ANGLE),
                ("linacc",  SensorFusionData.LINEAR_ACC),
                ("gravity", SensorFusionData.GRAVITY_VECTOR),
                ("accel",   SensorFusionData.CORRECTED_ACC),
                ("gyro",    SensorFusionData.CORRECTED_GYRO),
                ("mag",     SensorFusionData.CORRECTED_MAG),
            )
            for stream, signal_type in stream_signals:
                sig = libmw.mbl_mw_sensor_fusion_get_data_signal(
                    dev.board, signal_type,
                )
                cb = FnVoid_VoidP_DataP(self._make_cb(stream, parse_value))
                self._cb_refs.append(cb)
                self._subscribed_signals.append(sig)
                libmw.mbl_mw_datasignal_subscribe(sig, None, cb)
                libmw.mbl_mw_sensor_fusion_enable_data(dev.board, signal_type)

            libmw.mbl_mw_sensor_fusion_start(dev.board)
        except Exception:
            # Best-effort teardown so the next attempt starts from a clean slate.
            try:
                libmw.mbl_mw_sensor_fusion_stop(dev.board)
            except Exception:
                pass
            try:
                dev.disconnect()
            except Exception:
                pass
            self._device = None
            self.connected = False
            self._cb_refs = []
            self._subscribed_signals = []
            self._close_csvs()
            raise

    # ---------------------------------------------------------------- recording

    def begin_recording(self, out_dir: Path) -> None:
        """Start writing the 7 streams to imu_*.csv inside `out_dir`.

        Safe to call whether or not BLE is up yet — the per-stream BLE
        callbacks no-op when no writer is registered, so the worst case
        of calling this before start() is a recording that captures
        only post-connect data. If recording is already active in a
        different directory, those files are closed first and fresh
        ones are opened in the new location (used when the session
        page begins after device-check has already brought IMU up).
        """
        self.out_dir = out_dir
        if self._csv_fhs:
            self._close_csvs()
        out_dir.mkdir(parents=True, exist_ok=True)
        self._open_csvs()

    # ---------------------------------------------------------------- internals

    def _open_csvs(self) -> None:
        for stream, cols in _STREAM_COLUMNS.items():
            path = self.out_dir / f"imu_{stream}.csv"
            fh = open(path, "w", newline="")
            w = csv.writer(fh)
            w.writerow(("t_unix", "epoch_ms", *cols))
            self._csv_fhs[stream] = fh
            self._csv_writers[stream] = w

    def _close_csvs(self) -> None:
        with self._lock:
            for fh in self._csv_fhs.values():
                try:
                    fh.close()
                except Exception:
                    pass
            self._csv_fhs.clear()
            self._csv_writers.clear()

    def _make_cb(self, stream: str, parse_value):
        """Build a per-stream BLE notification handler.

        Each fusion signal has a different parsed type. We branch once per
        stream here (closure-captured) instead of dispatching inside the
        hot path.
        """
        def _cb(ctx, data):
            try:
                v = parse_value(data)
            except Exception:
                return
            t = now()
            epoch_ms = data.contents.epoch
            with self._lock:
                if stream == "quat":
                    qw = float(v.w); qx = float(v.x); qy = float(v.y); qz = float(v.z)
                    self._quat = (qw, qx, qy, qz)
                    row = (f"{t:.6f}", epoch_ms,
                           qw, qx, qy, qz, self._mag_calibration_accuracy)
                    self.sample_count += 1   # one count per pose
                elif stream == "euler":
                    # MetaWear EulerAngles fields: heading, yaw, pitch, roll.
                    # Heading is mag-referenced (0 = north), yaw is yaw-rate-
                    # integrated from gyro. We log both — they're related but
                    # not identical.
                    heading = float(v.heading)
                    yaw = float(v.yaw)
                    pitch = float(v.pitch)
                    roll = float(v.roll)
                    self._euler = (roll, pitch, yaw)
                    row = (f"{t:.6f}", epoch_ms, heading, pitch, roll, yaw)
                elif stream == "linacc":
                    ax, ay, az = float(v.x), float(v.y), float(v.z)
                    self._linacc = (ax, ay, az)
                    row = (f"{t:.6f}", epoch_ms, ax, ay, az)
                elif stream == "gravity":
                    gx, gy, gz = float(v.x), float(v.y), float(v.z)
                    row = (f"{t:.6f}", epoch_ms, gx, gy, gz)
                elif stream == "accel":
                    ax, ay, az = float(v.x), float(v.y), float(v.z)
                    self._accel = (ax, ay, az)
                    row = (f"{t:.6f}", epoch_ms, ax, ay, az)
                elif stream == "gyro":
                    gx, gy, gz = float(v.x), float(v.y), float(v.z)
                    self._gyro = (gx, gy, gz)
                    row = (f"{t:.6f}", epoch_ms, gx, gy, gz)
                elif stream == "mag":
                    mx, my, mz = float(v.x), float(v.y), float(v.z)
                    # CorrectedCartesianFloat carries an accuracy field
                    # (0–3); fall back to last value if absent.
                    self._mag_calibration_accuracy = int(
                        getattr(v, "accuracy", self._mag_calibration_accuracy)
                    )
                    row = (f"{t:.6f}", epoch_ms, mx, my, mz)
                else:
                    return
                self.last_sample_t = t
                w = self._csv_writers.get(stream)
                if w is not None:
                    try:
                        w.writerow(row)
                    except Exception:
                        pass
        return _cb

    # ---------------------------------------------------------------- stop

    def stop(self) -> None:
        if not self._device:
            self._close_csvs()
            return
        sdk = self._sdk
        libmw = sdk["libmetawear"]
        dev = self._device
        try:
            libmw.mbl_mw_sensor_fusion_stop(dev.board)
            for sig in self._subscribed_signals:
                try:
                    libmw.mbl_mw_datasignal_unsubscribe(sig)
                except Exception:
                    pass
        except Exception as e:
            self.error = f"teardown: {e}"
        try:
            dev.disconnect()
        except Exception:
            pass
        self._device = None
        self.connected = False
        self._cb_refs = []
        self._subscribed_signals = []
        self._close_csvs()
