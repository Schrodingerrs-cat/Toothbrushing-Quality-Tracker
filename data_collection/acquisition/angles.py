"""Hand-pose angle extraction, hooked to the video stream.

Reuses the palm-detection + hand-landmark ONNX pipeline from
`pi_deploy/`. We run the heavy palm detector every N frames (cached
bbox between), and the lightweight landmark model on every frame.

The video recorder calls `enqueue(frame, frame_index, t_unix)` from
its capture thread; we hand the work off to an internal worker so the
recorder is never blocked by ONNX inference.

Per-phase hand cardinality: `set_max_hands(n)` toggles how many palm
candidates the worker tracks. Brushing phase uses 1 (one-handed task,
matches the legacy pipeline). The negative-activity phase uses 2,
because activities like washing face / drinking water / combing hair
naturally involve both hands in frame.

Output schema (both files):
  `angles.csv`  — t_unix, frame_index, hand,
                  wrist_pitch_deg, wrist_roll_deg, valid
  `keypoints.csv` — t_unix, frame_index, hand,
                    x0, y0, z0, ..., x20, y20, z20

`hand` is "L" or "R" when a hand is detected; empty string for the
single placeholder row written when no hands are detected at all in
that frame. So a frame produces 1 row (no detection or one-hand mode)
or up to 2 rows (two-hand mode, both hands visible). x/y are pixel
coordinates in the source video frame; z is the MediaPipe-style depth
relative to the wrist in the model's normalized scale (dimensionless,
≈ ±0.2 in typical brushing-grip frames, smaller = closer to camera).
"""

from __future__ import annotations

import csv
import math
import queue
import sys
import threading
from math import degrees
from pathlib import Path
from typing import Optional

import numpy as np

from ..config import AnglesConfig, PI_DEPLOY
from ..utils.clock import now


# Pi_deploy modules use absolute-style imports (`from utils.utils import …`)
# rooted at the pi_deploy folder. Inject it once.
if str(PI_DEPLOY) not in sys.path:
    sys.path.insert(0, str(PI_DEPLOY))


def _load_pipeline(cfg: AnglesConfig):
    """Lazy import: don't pay onnxruntime startup cost unless angles run."""
    from model.palm_detection import PalmDetection  # type: ignore
    from model.hand_landmark import HandLandmark  # type: ignore
    from utils.utils import rotate_and_crop_rectangle  # type: ignore

    palm = PalmDetection(
        model_path=str(cfg.palm_model),
        score_threshold=cfg.detection_confidence,
        providers=["CPUExecutionProvider"],
    )
    lm = HandLandmark(
        model_path=str(cfg.landmark_model),
        providers=["CPUExecutionProvider"],
    )
    return palm, lm, rotate_and_crop_rectangle


def _keypoint_header() -> list[str]:
    """Header for keypoints.csv: t_unix, frame_index, hand, x0,y0,z0,...,x20,y20,z20."""
    header = ["t_unix", "frame_index", "hand"]
    for i in range(21):
        header += [f"x{i}", f"y{i}", f"z{i}"]
    return header


def _compute_angles(landmarks: np.ndarray) -> tuple[float, float]:
    """Two angles useful for brushing analysis, both in degrees.

    landmarks : (21, 2) — image-pixel coords from the upstream ONNX
                hand-landmark model. No z dimension.

    Returns
    -------
    pitch : angle of (wrist → middle MCP) above the image-X axis.
            +ve = pointing up, -ve = pointing down. range [-180, 180].
    roll  : angle of (index MCP → pinky MCP) line — the across-palm
            knuckle line, which is *parallel to a held brush handle*
            in a normal closed-fist grip. 0° = horizontal across the
            image.

    `brush_yaw` (the old `idx_mcp → idx_tip` vector) was removed: under
    a real brushing grip the index finger curls around the handle, so
    that vector points nowhere near where the brush points. The
    across-knuckle `roll` line is the geometrically correct proxy.
    """
    wrist = landmarks[0, :2]
    mid_mcp = landmarks[9, :2]
    idx_mcp = landmarks[5, :2]
    pky_mcp = landmarks[17, :2]

    pitch_v = mid_mcp - wrist
    roll_v = pky_mcp - idx_mcp

    pitch = degrees(math.atan2(-pitch_v[1], pitch_v[0]))   # invert y → screen up
    roll = degrees(math.atan2(-roll_v[1], roll_v[0]))
    return pitch, roll


class AnglesExtractor:
    def __init__(
        self,
        cfg: AnglesConfig,
        out_dir: Path,
        frame_size: tuple[int, int],
    ) -> None:
        self.cfg = cfg
        self.out_dir = out_dir
        self.frame_w, self.frame_h = frame_size
        self.error: Optional[str] = None

        self._palm = None
        self._lm = None
        self._rotate_crop = None
        # Cached palm detections, oldest valid for `palm_every_n` frames.
        # List of palm tuples `(sqn_rr_size, rotation, cx_norm, cy_norm)`.
        # Length is capped by `_max_hands`.
        self._cached_hands: list = []
        self._frame_idx_for_cached = -1
        # Cardinality of hands the worker tracks per frame. 1 for the
        # brushing phase (legacy behavior), 2 for activity phase. Toggle
        # at runtime via `set_max_hands(n)`.
        self._max_hands = 1

        self._csv_fh = None
        self._csv: Optional[csv.writer] = None
        self._kp_fh = None
        self._kp: Optional[csv.writer] = None
        self._q: "queue.Queue[Optional[tuple[np.ndarray, int, float]]]" = queue.Queue(maxsize=8)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        # Latest per-hand state, keyed by "L" or "R". Empty when no hand
        # detected in the freshness window.
        self._latest_per_hand: dict[str, np.ndarray] = {}
        self._latest_angles_per_hand: dict[str, tuple[float, float]] = {}
        self._latest_t_per_hand: dict[str, float] = {}
        self.frames_processed = 0
        self._write_csv = True
        # Wall-clock barrier set when a recording session starts. The
        # worker drops any frame whose capture timestamp is earlier
        # than this, so preview-mode frames that were already in the
        # queue (or already in flight inside _process_one's heavy ONNX
        # call) cannot leak into the start of angles.csv / keypoints.csv
        # with phantom frame_index values.
        self._record_start_t: Optional[float] = None

    # -------- public API --------

    def start(self, write_csv: bool = True) -> None:
        """Load models + start the worker thread.

        write_csv=False is for the device-check preview: we still detect
        and surface landmarks, but no files are opened.
        """
        try:
            self._palm, self._lm, self._rotate_crop = _load_pipeline(self.cfg)
        except Exception as e:
            self.error = f"hand pipeline load failed: {e}"
            raise

        self._write_csv = write_csv
        if write_csv:
            self._record_start_t = now()
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self._csv_fh = open(self.out_dir / "angles.csv", "w", newline="")
            self._csv = csv.writer(self._csv_fh)
            self._csv.writerow(
                ["t_unix", "frame_index", "hand",
                 "wrist_pitch_deg", "wrist_roll_deg", "valid"]
            )
            if self.cfg.save_keypoints:
                self._kp_fh = open(self.out_dir / "keypoints.csv", "w", newline="")
                self._kp = csv.writer(self._kp_fh)
                self._kp.writerow(_keypoint_header())

        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="angles", daemon=True)
        self._thread.start()

    def begin_recording(self) -> None:
        """Switch a preview-mode extractor into write-to-disk mode.

        Models stay loaded, the worker thread keeps running. Used when
        the operator finishes the device-check page and starts the
        labeled session — no need to reload the ONNX models.
        """
        if self._write_csv or self._thread is None:
            return
        # Drop preview-mode frames that are queued or in flight. Combined
        # with the _record_start_t barrier checked in _process_one, this
        # prevents phantom rows at the start of angles.csv / keypoints.csv.
        self._record_start_t = now()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self.frames_processed = 0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._csv_fh = open(self.out_dir / "angles.csv", "w", newline="")
        self._csv = csv.writer(self._csv_fh)
        self._csv.writerow(
            ["t_unix", "frame_index", "hand",
             "wrist_pitch_deg", "wrist_roll_deg", "valid"]
        )
        if self.cfg.save_keypoints:
            self._kp_fh = open(self.out_dir / "keypoints.csv", "w", newline="")
            self._kp = csv.writer(self._kp_fh)
            self._kp.writerow(_keypoint_header())
        self._write_csv = True

    def set_out_dir(self, out_dir: Path) -> None:
        """Repoint the output dir; only effective before begin_recording."""
        self.out_dir = out_dir

    def stop(self) -> None:
        self._stop.set()
        # Wake worker even if queue is empty.
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        for fh in (self._csv_fh, self._kp_fh):
            if fh is not None:
                fh.close()
        self._csv_fh = self._kp_fh = None
        self._csv = self._kp = None

    def enqueue(self, frame: np.ndarray, frame_index: int, t_unix: float) -> None:
        """Called from the video capture thread. Drops frames if backed up."""
        try:
            self._q.put_nowait((frame, frame_index, t_unix))
        except queue.Full:
            pass

    def set_max_hands(self, n: int) -> None:
        """Toggle how many palm candidates the worker tracks per frame.

        1 = legacy single-hand mode (brushing). 2 = both hands (negative-
        activity phase). Cheap to flip mid-session — palm detector is
        cardinality-agnostic; only the post-process slice changes.
        """
        n = max(1, min(2, int(n)))
        with self._lock:
            if n != self._max_hands:
                self._max_hands = n
                # Drop the cached hands so the next frame re-runs palm at
                # the new cardinality, instead of carrying old single-hand
                # caches into a two-hand window (or vice-versa).
                self._cached_hands = []

    def latest(self) -> Optional[tuple[float, float]]:
        """Latest (pitch, roll) for *some* hand — first available. Live overlay only."""
        with self._lock:
            for v in self._latest_angles_per_hand.values():
                return v
            return None

    def latest_landmarks(
        self, max_age_s: float = 0.5
    ) -> dict[str, np.ndarray]:
        """Per-hand landmark arrays in image-pixel coords, fresher than max_age_s.

        Returns a dict keyed by "L"/"R" (empty if no hands detected
        recently). Used by the live overlay so the operator can verify
        the ONNX pipeline is actually picking up their hand(s).
        """
        out: dict[str, np.ndarray] = {}
        with self._lock:
            cutoff = now() - max_age_s
            for hand, lm in self._latest_per_hand.items():
                if self._latest_t_per_hand.get(hand, 0.0) >= cutoff:
                    out[hand] = lm.copy()
        return out

    def latest_angles_per_hand(
        self, max_age_s: float = 0.5
    ) -> dict[str, tuple[float, float]]:
        """Per-hand (pitch, roll) tuples, freshness-filtered."""
        out: dict[str, tuple[float, float]] = {}
        with self._lock:
            cutoff = now() - max_age_s
            for hand, ang in self._latest_angles_per_hand.items():
                if self._latest_t_per_hand.get(hand, 0.0) >= cutoff:
                    out[hand] = ang
        return out

    # -------- worker --------

    def _loop(self) -> None:
        cap_w, cap_h = self.frame_w, self.frame_h
        wh_ratio = cap_w / max(cap_h, 1)
        while not self._stop.is_set():
            item = self._q.get()
            if item is None:
                return
            try:
                self._process_one(item, cap_w, cap_h, wh_ratio)
            except Exception as e:
                # An unexpected error in one frame must NOT kill the
                # worker — that would leave the device-check page hung
                # waiting for landmarks that will never arrive.
                self.error = f"angles loop: {type(e).__name__}: {e}"
                try:
                    self._write_invalid(item[1], item[2])
                except Exception:
                    pass

    def _process_one(
        self,
        item: tuple,
        cap_w: int,
        cap_h: int,
        wh_ratio: float,
    ) -> None:
        frame, idx, t = item
        # Drop frames captured before the recording barrier. Combined with
        # the queue drain in begin_recording(), this rejects preview-mode
        # frames that were already in flight when CSVs were opened.
        if self._record_start_t is not None and t < self._record_start_t:
            return

        with self._lock:
            max_hands = self._max_hands
        run_palm = (
            (idx % self.cfg.palm_every_n == 0)
            or len(self._cached_hands) == 0
        )
        if run_palm:
            try:
                hands = self._palm(frame)  # type: ignore[misc]
            except Exception as e:
                self.error = f"palm: {e}"
                hands = []
            self._cached_hands = list(hands[:max_hands])
            self._frame_idx_for_cached = idx

        if not self._cached_hands:
            self._write_invalid(idx, t)
            return

        # Mirror pi_deploy/run.py bbox math exactly — int pixel coords
        # with explicit clamping to image bounds. Keeping this in sync
        # with pi_deploy means the landmark model sees identically
        # framed crops to inference at deploy time. Stack rects across
        # cached hands so the landmark model can batch.
        rects_rows = []
        for cached in self._cached_hands:
            sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y = cached
            cx = int(sqn_rr_center_x * cap_w)
            cy = int(sqn_rr_center_y * cap_h)
            xmin = int((sqn_rr_center_x - (sqn_rr_size / 2)) * cap_w)
            xmax = int((sqn_rr_center_x + (sqn_rr_size / 2)) * cap_w)
            ymin = int((sqn_rr_center_y - (sqn_rr_size * wh_ratio / 2)) * cap_h)
            ymax = int((sqn_rr_center_y + (sqn_rr_size * wh_ratio / 2)) * cap_h)
            xmin = max(0, xmin); xmax = min(cap_w, xmax)
            ymin = max(0, ymin); ymax = min(cap_h, ymax)
            rects_rows.append(
                [cx, cy, (xmax - xmin), (ymax - ymin), math.degrees(rotation)]
            )
        rects = np.asarray(rects_rows, dtype=np.float32)
        try:
            crops = self._rotate_crop(  # type: ignore[misc]
                image=frame, rects_tmp=rects,
                operation_when_cropping_out_of_range="padding",
            )
            if len(crops) == 0 or any(c.size == 0 for c in crops):
                self._write_invalid(idx, t)
                return
            landmarks_list, lr_meta = self._lm(  # type: ignore[misc]
                images=crops, rects=rects
            )
            # Z (depth per landmark) is stashed on the wrapper instance
            # immediately after __call__. Order matches landmarks_list.
            z_list = list(getattr(self._lm, "last_z", []) or [])
        except Exception as e:
            self.error = f"landmark: {e}"
            self._write_invalid(idx, t)
            return

        if len(landmarks_list) == 0:
            self._write_invalid(idx, t)
            return

        # Per-hand processing. lr_meta[i] is
        #   [rotated_image_width, rotated_image_height, 0=left | 1=right]
        per_hand_results: dict[
            str, tuple[np.ndarray, np.ndarray, tuple[float, float]]
        ] = {}
        for i, lm_raw in enumerate(landmarks_list):
            lm = np.asarray(lm_raw, dtype=np.float64)
            # Z may be absent if the upstream wrapper is an older version
            # without the last_z attribute — fall back to zeros so the CSV
            # column count stays stable instead of silently varying.
            if i < len(z_list) and z_list[i] is not None and len(z_list[i]) == 21:
                z = np.asarray(z_list[i], dtype=np.float64)
            else:
                z = np.zeros(21, dtype=np.float64)
            try:
                hand_label = "L" if float(lr_meta[i][2]) < 0.5 else "R"
            except (IndexError, TypeError):
                hand_label = "R"  # safe default
            pitch, roll = _compute_angles(lm)
            # If both detections collapse to the same label (rare, but
            # the ONNX classifier sometimes mispredicts), keep the one
            # with the larger palm bbox — almost always the closer hand.
            if hand_label in per_hand_results:
                prev_lm, _, _ = per_hand_results[hand_label]
                prev_size = (prev_lm[:, 0].ptp() + prev_lm[:, 1].ptp())
                this_size = (lm[:, 0].ptp() + lm[:, 1].ptp())
                if this_size <= prev_size:
                    continue
            per_hand_results[hand_label] = (lm, z, (pitch, roll))

        # Publish the latest snapshot. Keys not in this frame are
        # dropped — `latest_landmarks(max_age_s=…)` will then skip them
        # naturally. This avoids stale ghosts on the overlay.
        with self._lock:
            self._latest_per_hand = {h: r[0] for h, r in per_hand_results.items()}
            self._latest_angles_per_hand = {h: r[2] for h, r in per_hand_results.items()}
            self._latest_t_per_hand = {h: t for h in per_hand_results}

        # Write one row per detected hand into both CSVs.
        for hand_label, (lm, z, (pitch, roll)) in per_hand_results.items():
            if self._csv is not None:
                self._csv.writerow(
                    [f"{t:.6f}", idx, hand_label,
                     f"{pitch:.3f}", f"{roll:.3f}", 1]
                )
            if self._kp is not None:
                row = [f"{t:.6f}", idx, hand_label]
                for p, zi in zip(lm, z):
                    row += [f"{p[0]:.3f}", f"{p[1]:.3f}", f"{float(zi):.6f}"]
                self._kp.writerow(row)
        self.frames_processed += 1

    def _write_invalid(self, idx: int, t: float) -> None:
        """No hands detected this frame — write a single placeholder row.

        Empty `hand` column distinguishes "we tried, no hand" from
        "we didn't try" (the latter wouldn't have a row at all).
        """
        with self._lock:
            self._latest_per_hand = {}
            self._latest_angles_per_hand = {}
            self._latest_t_per_hand = {}
        if self._csv is not None:
            self._csv.writerow([f"{t:.6f}", idx, "", "", "", 0])
        if self._kp is not None:
            self._kp.writerow([f"{t:.6f}", idx, ""] + [""] * (21 * 3))
