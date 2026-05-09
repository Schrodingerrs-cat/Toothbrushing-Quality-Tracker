"""Hand-pose angle extraction, hooked to the video stream.

Reuses the palm-detection + hand-landmark ONNX pipeline from
`pi_deploy/`. We run the heavy palm detector every N frames (cached
bbox between), and the lightweight landmark model on every frame.

The video recorder calls `enqueue(frame, frame_index, t_unix)` from
its capture thread; we hand the work off to an internal worker so the
recorder is never blocked by ONNX inference.

Output: `angles.csv` with three derived angles aimed at brushing
analysis. `keypoints.csv` dumps all 21 × (x, y) per frame — pixel
coordinates in the source video frame. The upstream ONNX hand-landmark
model returns 2D pixel coordinates only (no z); see
`pi_deploy/model/hand_landmark/hand_landmark.py`.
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


def _compute_angles(landmarks: np.ndarray) -> tuple[float, float, float]:
    """Three angles useful for brushing analysis, all in degrees.

    landmarks : (21, 2) — image-pixel coords from the upstream ONNX
                hand-landmark model. No z dimension.

    Returns
    -------
    pitch : angle of (wrist → middle MCP) above the image-X axis.
            +ve = pointing up, -ve = pointing down. range [-180, 180].
    roll  : angle of (index MCP → pinky MCP) line. Captures hand roll
            about the forearm axis. 0° = horizontal across the image.
    brush_yaw : direction of the (index MCP → index tip) line projected
            onto the image plane — proxy for which way the brush head
            is pointed. 0° = right, 90° = up.
    """
    wrist = landmarks[0, :2]
    mid_mcp = landmarks[9, :2]
    idx_mcp = landmarks[5, :2]
    pky_mcp = landmarks[17, :2]
    idx_tip = landmarks[8, :2]

    pitch_v = mid_mcp - wrist
    roll_v = pky_mcp - idx_mcp
    brush_v = idx_tip - idx_mcp

    pitch = degrees(math.atan2(-pitch_v[1], pitch_v[0]))   # invert y → screen up
    roll = degrees(math.atan2(-roll_v[1], roll_v[0]))
    brush_yaw = degrees(math.atan2(-brush_v[1], brush_v[0]))
    return pitch, roll, brush_yaw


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
        self._cached_hand = None
        self._frame_idx_for_cached = -1

        self._csv_fh = None
        self._csv: Optional[csv.writer] = None
        self._kp_fh = None
        self._kp: Optional[csv.writer] = None
        self._q: "queue.Queue[Optional[tuple[np.ndarray, int, float]]]" = queue.Queue(maxsize=8)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[tuple[float, float, float]] = None
        self._latest_landmarks: Optional[np.ndarray] = None
        self._latest_landmarks_t: float = 0.0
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
                ["t_unix", "frame_index", "wrist_pitch_deg",
                 "wrist_roll_deg", "brush_yaw_deg", "valid"]
            )
            if self.cfg.save_keypoints:
                self._kp_fh = open(self.out_dir / "keypoints.csv", "w", newline="")
                self._kp = csv.writer(self._kp_fh)
                header = ["t_unix", "frame_index"]
                for i in range(21):
                    header += [f"x{i}", f"y{i}"]
                self._kp.writerow(header)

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
            ["t_unix", "frame_index", "wrist_pitch_deg",
             "wrist_roll_deg", "brush_yaw_deg", "valid"]
        )
        if self.cfg.save_keypoints:
            self._kp_fh = open(self.out_dir / "keypoints.csv", "w", newline="")
            self._kp = csv.writer(self._kp_fh)
            header = ["t_unix", "frame_index"]
            for i in range(21):
                header += [f"x{i}", f"y{i}"]
            self._kp.writerow(header)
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

    def latest(self) -> Optional[tuple[float, float, float]]:
        with self._lock:
            return self._latest

    def latest_landmarks(self, max_age_s: float = 0.5) -> Optional[np.ndarray]:
        """21x3 landmark array in image-pixel coords, or None if stale/missing.

        Used by the live overlay so the operator can verify the ONNX
        pipeline is actually picking up their hand.
        """
        with self._lock:
            if self._latest_landmarks is None:
                return None
            if (now() - self._latest_landmarks_t) > max_age_s:
                return None
            return self._latest_landmarks.copy()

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
        run_palm = (idx % self.cfg.palm_every_n == 0) or self._cached_hand is None
        if run_palm:
            try:
                hands = self._palm(frame)  # type: ignore[misc]
            except Exception as e:
                self.error = f"palm: {e}"
                hands = []
            self._cached_hand = hands[0] if len(hands) > 0 else None
            self._frame_idx_for_cached = idx

        if self._cached_hand is None:
            self._write_invalid(idx, t)
            return

        # Mirror pi_deploy/run.py bbox math exactly — int pixel coords
        # with explicit clamping to image bounds. Keeping this in sync
        # with pi_deploy means the landmark model sees identically
        # framed crops to inference at deploy time.
        sqn_rr_size, rotation, sqn_rr_center_x, sqn_rr_center_y = self._cached_hand
        cx = int(sqn_rr_center_x * cap_w)
        cy = int(sqn_rr_center_y * cap_h)
        xmin = int((sqn_rr_center_x - (sqn_rr_size / 2)) * cap_w)
        xmax = int((sqn_rr_center_x + (sqn_rr_size / 2)) * cap_w)
        ymin = int((sqn_rr_center_y - (sqn_rr_size * wh_ratio / 2)) * cap_h)
        ymax = int((sqn_rr_center_y + (sqn_rr_size * wh_ratio / 2)) * cap_h)
        xmin = max(0, xmin); xmax = min(cap_w, xmax)
        ymin = max(0, ymin); ymax = min(cap_h, ymax)
        rects = np.asarray(
            [[cx, cy, (xmax - xmin), (ymax - ymin), math.degrees(rotation)]],
            dtype=np.float32,
        )
        try:
            crops = self._rotate_crop(  # type: ignore[misc]
                image=frame, rects_tmp=rects,
                operation_when_cropping_out_of_range="padding",
            )
            if len(crops) == 0 or crops[0].size == 0:
                self._write_invalid(idx, t)
                return
            landmarks_list, _ = self._lm(images=crops, rects=rects)  # type: ignore[misc]
        except Exception as e:
            self.error = f"landmark: {e}"
            self._write_invalid(idx, t)
            return

        if len(landmarks_list) == 0:
            self._write_invalid(idx, t)
            return

        lm = np.asarray(landmarks_list[0], dtype=np.float64)
        pitch, roll, yaw = _compute_angles(lm)
        with self._lock:
            self._latest = (pitch, roll, yaw)
            self._latest_landmarks = lm
            self._latest_landmarks_t = t
        if self._csv is not None:
            self._csv.writerow(
                [f"{t:.6f}", idx, f"{pitch:.3f}", f"{roll:.3f}",
                 f"{yaw:.3f}", 1]
            )
        if self._kp is not None:
            row = [f"{t:.6f}", idx]
            for p in lm:
                row += [f"{p[0]:.3f}", f"{p[1]:.3f}"]
            self._kp.writerow(row)
        self.frames_processed += 1

    def _write_invalid(self, idx: int, t: float) -> None:
        with self._lock:
            self._latest_landmarks = None
        if self._csv is not None:
            self._csv.writerow([f"{t:.6f}", idx, "", "", "", 0])
        # Keep keypoints.csv row-aligned with angles.csv (one row per enqueued frame).
        if self._kp is not None:
            self._kp.writerow([f"{t:.6f}", idx] + [""] * (21 * 2))
