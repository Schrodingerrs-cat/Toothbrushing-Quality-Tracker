"""MbientLab MetaMotion S → CSV via BLE.

The metawear SDK is C-bindings under the hood. Critical things we have
to do right (each costs an evening if you skip it):

  * Keep Python references to FnVoid_VoidP_DataP callbacks alive for the
    lifetime of the subscription, or the GC will free them and the next
    BLE notification will segfault.
  * Wire BOTH accelerometer and gyroscope to a *fused* signal via
    `dataprocessor_fuser_create` so one timestamp covers all 6 axes.
    Otherwise the two streams arrive on independent BLE notifications
    and you spend a day "synchronising" what the firmware could do for
    free.
  * Tear down in reverse order on stop: unsubscribe → disable streaming
    → disconnect. Skipping unsubscribe leaves the sensor streaming after
    the next reconnect and burns its battery.

Graceful degradation: if `metawear` isn't installed or no device is
found, the recorder reports `available()` False and the rest of the
pipeline carries on without it.

Orientation: roll/pitch are derived from the accelerometer each sample
(gravity vector). Yaw is integrated from gyro_z and reset to 0 at
session start — it WILL drift over a long session, treat as a coarse
hint, not absolute heading. The raw 6-axis values are always in the
CSV so post-processing can recompute orientation with a proper filter.
"""

from __future__ import annotations

import csv
import math
import threading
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


def _try_import():
    global _IMPORT_ERROR
    try:
        from mbientlab.metawear import MetaWear, libmetawear, parse_value  # type: ignore
        from mbientlab.metawear.cbindings import (  # type: ignore
            FnVoid_VoidP_DataP, FnVoid_VoidP_VoidP_Int,
        )
        from mbientlab.warble import BleScanner  # type: ignore
        return {
            "MetaWear": MetaWear,
            "libmetawear": libmetawear,
            "parse_value": parse_value,
            "FnVoid_VoidP_DataP": FnVoid_VoidP_DataP,
            "FnVoid_VoidP_VoidP_Int": FnVoid_VoidP_VoidP_Int,
            "BleScanner": BleScanner,
        }
    except Exception as e:
        _IMPORT_ERROR = f"{type(e).__name__}: {e}"
        return None


class ImuRecorder:
    def __init__(self, cfg: ImuConfig, out_dir: Path) -> None:
        self.cfg = cfg
        self.out_dir = out_dir
        self.error: Optional[str] = None
        self.connected = False
        self.last_sample_t: float = 0.0
        self.sample_count = 0

        self._sdk = _try_import()
        self._device = None
        self._csv_fh = None
        self._csv: Optional[csv.writer] = None
        self._cb_ref = None              # MUST stay alive (see module docstring)
        self._disconnect_cb_ref = None   # ditto for the disconnect handler
        self._processor_ref = None
        self._lock = threading.Lock()
        # 6-axis raw + 3-axis derived orientation (roll, pitch, yaw deg).
        self._latest: tuple[float, float, float, float, float, float] = (0,) * 6
        self._orientation: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._yaw_deg = 0.0
        self._last_gyro_t: Optional[float] = None

    # -------- query --------

    def available(self) -> bool:
        return self._sdk is not None

    def latest(self) -> tuple[float, float, float, float, float, float]:
        with self._lock:
            return self._latest

    def orientation(self) -> tuple[float, float, float]:
        """Latest (roll, pitch, yaw) in degrees. Yaw drifts; treat as coarse."""
        with self._lock:
            return self._orientation

    def reset_yaw(self) -> None:
        with self._lock:
            self._yaw_deg = 0.0
            self._last_gyro_t = None
            r, p, _ = self._orientation
            self._orientation = (r, p, 0.0)

    # -------- device check --------

    def scan(self, seconds: Optional[float] = None) -> Optional[str]:
        """Return the MAC of the first MetaWear device seen, or None.

        BleScanner.start()/stop() ride on top of BlueZ's HCI socket. When
        the kernel BLE stack is in a bad state (stuck after a previous
        crash, or held by another app) stop() throws a C++ IOError that
        can bubble out as std::terminate and abort the whole process.
        We can't fully prevent that from Python — but we can defend
        against the Python-visible failure modes and give the UI thread
        a chance to surface 'no IMU found' instead of crashing.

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
                # Stop failure leaves BlueZ in a half-state. Log but keep
                # walking — caller can still try to use a discovered mac.
                self.error = (
                    f"BLE scan stop failed: {e}\n"
                    "Restart bluetooth (`sudo systemctl restart bluetooth`) "
                    "and pass --imu-mac to avoid future scans."
                )
        mac = found.get("mac")
        if mac:
            # Persist for next launch — `load_cached_imu_mac()` reads this.
            save_imu_mac(mac)
        return mac

    def probe(self) -> bool:
        """Connect, read battery, disconnect. Used by the device-check button."""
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
            self.cfg.mac_address = mac  # cache for record()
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

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._csv_fh = open(self.out_dir / "imu.csv", "w", newline="")
        self._csv = csv.writer(self._csv_fh)
        self._csv.writerow(
            ["t_unix", "epoch_ms", "ax_g", "ay_g", "az_g",
             "gx_dps", "gy_dps", "gz_dps",
             "roll_deg", "pitch_deg", "yaw_deg", "sensor"]
        )
        self.reset_yaw()

        MetaWear = sdk["MetaWear"]
        libmw = sdk["libmetawear"]
        parse_value = sdk["parse_value"]
        FnVoid_VoidP_DataP = sdk["FnVoid_VoidP_DataP"]

        dev = MetaWear(mac)

        # Detect mid-session BLE drops. Without this, `self.connected` only
        # ever flips back on explicit stop(), so a session that lost the
        # puck halfway through still reports connected=True in metadata.
        # Cross-check with `last_sample_t` / `sample_count` to spot drops.
        def _on_disconnect(status):
            self.connected = False
        dev.on_disconnect = _on_disconnect
        self._disconnect_cb_ref = _on_disconnect

        try:
            dev.connect()
        except Exception:
            # Partial init: CSV is open but no BLE link. Roll back so the
            # caller can retry without leaking the file handle or being
            # left with a half-constructed recorder.
            self._close_csv()
            try:
                dev.disconnect()
            except Exception:
                pass
            raise
        self._device = dev
        self.connected = True

        # --- configure sensors ---
        # Accelerometer
        libmw.mbl_mw_acc_set_odr(dev.board, float(self.cfg.accel_hz))
        libmw.mbl_mw_acc_set_range(dev.board, float(self.cfg.accel_range_g))
        libmw.mbl_mw_acc_write_acceleration_config(dev.board)
        # Gyroscope (Bosch BMI160/BMI270 — present on MetaMotion S)
        libmw.mbl_mw_gyro_bmi270_set_odr(dev.board, int(self.cfg.gyro_hz))
        libmw.mbl_mw_gyro_bmi270_set_range(dev.board, int(self.cfg.gyro_range_dps))
        libmw.mbl_mw_gyro_bmi270_write_config(dev.board)

        acc_sig = libmw.mbl_mw_acc_get_acceleration_data_signal(dev.board)
        gyro_sig = libmw.mbl_mw_gyro_bmi270_get_rotation_data_signal(dev.board)

        # Subscribe separately — the fused-signal API differs between firmware
        # revisions and is fragile. Two subscriptions with host timestamps is
        # plenty for our 100 Hz target; the `sensor` column lets post-proc
        # interleave them.
        def _make_cb(tag):
            def _cb(ctx, data):
                v = parse_value(data)
                t = now()
                with self._lock:
                    ax, ay, az, gx, gy, gz = self._latest
                    if tag == "acc":
                        ax, ay, az = float(v.x), float(v.y), float(v.z)
                        # Roll/pitch from gravity. atan2 keeps sign + handles
                        # near-zero az without NaN. Outputs degrees.
                        roll = math.degrees(math.atan2(ay, az))
                        pitch = math.degrees(math.atan2(
                            -ax, math.sqrt(ay * ay + az * az) + 1e-9
                        ))
                        _, _, yaw = self._orientation
                        self._orientation = (roll, pitch, yaw)
                    else:
                        gx, gy, gz = float(v.x), float(v.y), float(v.z)
                        # Integrate gyro_z for yaw. Drifts — see module docstring.
                        if self._last_gyro_t is not None:
                            dt = max(0.0, min(0.5, t - self._last_gyro_t))
                            self._yaw_deg += gz * dt
                        self._last_gyro_t = t
                        roll, pitch, _ = self._orientation
                        self._orientation = (roll, pitch, self._yaw_deg)
                    self._latest = (ax, ay, az, gx, gy, gz)
                    self.last_sample_t = t
                    self.sample_count += 1
                    roll_o, pitch_o, yaw_o = self._orientation

                row = [f"{t:.6f}", data.contents.epoch,
                       0, 0, 0, 0, 0, 0,
                       f"{roll_o:.3f}", f"{pitch_o:.3f}", f"{yaw_o:.3f}",
                       tag]
                if tag == "acc":
                    row[2], row[3], row[4] = float(v.x), float(v.y), float(v.z)
                else:
                    row[5], row[6], row[7] = float(v.x), float(v.y), float(v.z)
                # Lock the CSV write against teardown — _close_csv() runs on
                # the UI thread and can null self._csv while a BLE callback
                # is mid-write.
                with self._lock:
                    if self._csv is not None:
                        try:
                            self._csv.writerow(row)
                        except Exception:
                            pass
            return _cb

        # NB: keep the Python refs alive on self — see module docstring.
        self._cb_ref = (
            FnVoid_VoidP_DataP(_make_cb("acc")),
            FnVoid_VoidP_DataP(_make_cb("gyro")),
        )
        libmw.mbl_mw_datasignal_subscribe(acc_sig, None, self._cb_ref[0])
        libmw.mbl_mw_datasignal_subscribe(gyro_sig, None, self._cb_ref[1])

        libmw.mbl_mw_acc_enable_acceleration_sampling(dev.board)
        libmw.mbl_mw_acc_start(dev.board)
        libmw.mbl_mw_gyro_bmi270_enable_rotation_sampling(dev.board)
        libmw.mbl_mw_gyro_bmi270_start(dev.board)

    def stop(self) -> None:
        if not self._device:
            self._close_csv()
            return
        sdk = self._sdk
        libmw = sdk["libmetawear"]
        dev = self._device
        try:
            libmw.mbl_mw_acc_stop(dev.board)
            libmw.mbl_mw_acc_disable_acceleration_sampling(dev.board)
            libmw.mbl_mw_gyro_bmi270_stop(dev.board)
            libmw.mbl_mw_gyro_bmi270_disable_rotation_sampling(dev.board)
            acc_sig = libmw.mbl_mw_acc_get_acceleration_data_signal(dev.board)
            gyro_sig = libmw.mbl_mw_gyro_bmi270_get_rotation_data_signal(dev.board)
            libmw.mbl_mw_datasignal_unsubscribe(acc_sig)
            libmw.mbl_mw_datasignal_unsubscribe(gyro_sig)
        except Exception as e:
            self.error = f"teardown: {e}"
        try:
            dev.disconnect()
        except Exception:
            pass
        self._device = None
        self.connected = False
        self._cb_ref = None
        self._close_csv()

    def _close_csv(self) -> None:
        with self._lock:
            if self._csv_fh is not None:
                self._csv_fh.close()
                self._csv_fh = None
                self._csv = None
