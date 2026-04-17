"""
Toothbrushing-oriented tracking from hand landmarks (21 points).

Landmarks may be (21, 2) pixel coords as produced by this repo's ONNX pipeline,
or (21, 3) with z depth.  Missing z is treated as 0.
All angle computations use normalised 3-D vectors.

Public API
----------
get_wrist_vector(landmarks)      -> np.ndarray (3,)
get_roll_vector(landmarks)       -> np.ndarray (3,)
compute_angles(landmarks)        -> (tilt_deg, swing_deg, roll_deg)
classify_tooth_zone(landmarks)   -> (jaw, side, surface)
BrushingMotionClassifier         -> sliding-window motion label
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Sequence, Tuple, Union

import numpy as np

from utils.math_utils import as_xyz, cross3, normalize_vec

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe / ONNX hand model — same numbering)
# ---------------------------------------------------------------------------
_IDX_WRIST      = 0
_IDX_INDEX_MCP  = 5
_IDX_MIDDLE_MCP = 9
_IDX_RING_MCP   = 13
_IDX_PINKY_MCP  = 17

LandmarksLike = Union[np.ndarray, Sequence[Sequence[float]]]


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def get_wrist_vector(landmarks: LandmarksLike) -> np.ndarray:
    """
    Primary direction along the hand axis.
    Returns the vector from wrist (0) toward middle MCP (9).
    This approximates the axis of a tool held in the palm.
    """
    lm = as_xyz(landmarks)
    return lm[_IDX_MIDDLE_MCP] - lm[_IDX_WRIST]


def get_roll_vector(landmarks: LandmarksLike) -> np.ndarray:
    """
    Vector normal to the palm plane.
    Computed as the cross product of:
      v_up   = middle MCP - wrist   (finger direction)
      v_side = pinky MCP  - wrist   (across-palm direction)
    Points roughly away from the palm face.
    """
    lm     = as_xyz(landmarks)
    wrist   = lm[_IDX_WRIST]
    mid_mcp = lm[_IDX_MIDDLE_MCP]
    pin_mcp = lm[_IDX_PINKY_MCP]

    v_up   = mid_mcp - wrist
    v_side = pin_mcp - wrist
    return cross3(v_up, v_side)


# ---------------------------------------------------------------------------
# Angle computation
# ---------------------------------------------------------------------------

def compute_angles(landmarks: LandmarksLike) -> Tuple[float, float, float]:
    """
    Compute three orientation angles from hand landmarks.

    Returns
    -------
    tilt_deg : float
        Vertical tilt of the wrist vector in degrees.
        Positive  → brush pointing upward   (upper-jaw heuristic).
        Negative  → brush pointing downward (lower-jaw heuristic).
        Range ≈ –90 to +90.

    swing_deg : float
        Horizontal swing (left/right in camera space).
        Negative → swung toward user's left  (left molars).
        Positive → swung toward user's right (right molars).
        Near 0   → front teeth.
        Range ≈ –180 to +180.

    roll_deg : float
        Rotation of the palm around the wrist vector.
        Near   0° → palm faces camera  → outer (cheek) surface.
        Near ±90° → palm rotated 90°   → inner (tongue) surface.
        Range ≈ –180 to +180.

    Notes
    -----
    When z ≈ 0 (2-D pixel landmarks from this repo) the swing_deg
    falls back to arctan2(x, –y) which is stable and gives a
    reasonable left/right estimate from the 2-D projection alone.
    """
    lm  = as_xyz(landmarks)
    vec = normalize_vec(get_wrist_vector(lm))

    # --- tilt: inverted screen-Y so "up" gives positive tilt ---
    tilt_deg = float(np.degrees(np.arcsin(np.clip(-vec[1], -1.0, 1.0))))

    # --- swing: use depth when available, fall back for 2-D input ---
    if abs(vec[2]) > 1e-4:
        swing_deg = float(np.degrees(np.arctan2(vec[0], -vec[2])))
    else:
        # 2-D fallback: angle of the projected hand axis in the image plane
        swing_deg = float(np.degrees(np.arctan2(vec[0], -vec[1] + 1e-9)))

    # --- roll: angle of the palm-normal projected onto the XY plane ---
    roll_raw = get_roll_vector(lm)
    roll_vec = normalize_vec(roll_raw)
    xy = float(np.hypot(roll_vec[0], roll_vec[1]))

    if xy > 1e-4:
        roll_deg = float(np.degrees(np.arctan2(roll_vec[0], roll_vec[1])))
    elif abs(roll_vec[2]) > 1e-4:
        # Palm normal is almost entirely along the optical axis
        roll_deg = float(np.sign(roll_vec[2]) * 90.0)
    else:
        roll_deg = 0.0

    return tilt_deg, swing_deg, roll_deg


# ---------------------------------------------------------------------------
# Zone classification
# ---------------------------------------------------------------------------

def classify_tooth_zone(landmarks: LandmarksLike) -> Tuple[str, str, str]:
    """
    Map the current hand pose to the tooth zone being brushed.

    Jaw and side come from the *brush axis direction* (unit vector along
    pinky MCP → index MCP) in image space. This direction is
    location-invariant — it does not depend on where the hand sits in
    the frame — and flips cleanly when the wrist pronates to brush
    lower teeth.

    Returns
    -------
    jaw : 'upper' | 'lower' | 'neutral'
        Vertical component of the brush axis unit vector (pixel y down).
        upper   → ay < -0.30   (brush axis points up)
        lower   → ay >  0.30   (brush axis points down)
        neutral → brush axis close to horizontal

    side : 'left_molars' | 'right_molars' | 'front'
        Horizontal component of the brush axis. Mirror-view convention:
        user-left == screen-left.
        left_molars   → ax < -0.45   (brush axis points left)
        right_molars  → ax >  0.45   (brush axis points right)
        front         → brush axis close to vertical

    surface : 'outer' | 'inner'
        Palm-normal roll, unchanged.
    """
    lm = as_xyz(landmarks)
    idx_mcp = lm[_IDX_INDEX_MCP, :2]
    pin_mcp = lm[_IDX_PINKY_MCP, :2]

    knuckle_vec = idx_mcp - pin_mcp
    knuckle_len = float(np.linalg.norm(knuckle_vec))
    if knuckle_len < 1e-3:
        ax, ay = 0.0, 0.0
    else:
        ax = float(knuckle_vec[0]) / knuckle_len
        ay = float(knuckle_vec[1]) / knuckle_len   # pixel y: positive = down

    # --- jaw (brush axis vertical direction) ---
    if ay < -0.30:
        jaw = "upper"
    elif ay > 0.30:
        jaw = "lower"
    else:
        jaw = "neutral"

    # --- side (brush axis horizontal direction, mirror-view) ---
    if ax < -0.45:
        side = "left_molars"
    elif ax > 0.45:
        side = "right_molars"
    else:
        side = "front"

    # --- surface: palm-normal roll, folded into 0–180 for symmetry ---
    _, _, roll_deg = compute_angles(landmarks)
    roll_abs = abs(roll_deg % 180.0)
    surface  = "outer" if (roll_abs < 45.0 or roll_abs > 135.0) else "inner"

    return jaw, side, surface


# ---------------------------------------------------------------------------
# Motion classifier
# ---------------------------------------------------------------------------

class BrushingMotionClassifier:
    """
    Sliding-window motion label derived from per-frame angle history.

    Labels
    ------
    'stationary'      → little movement in any axis
    'horizontal_scrub'→ swing oscillates, tilt stable
    'vertical_stroke' → tilt oscillates, swing stable
    'circular'        → both axes active and out of phase
    'mixed'           → significant motion that doesn't fit above patterns

    Usage
    -----
    classifier = BrushingMotionClassifier(window=20)

    # per-frame update (call once per detected hand per frame):
    classifier.update(landmarks)

    # query the current label at any time:
    label = classifier.classify()

    # reset when tracking is lost:
    classifier.reset()
    """

    def __init__(self, window: int = 20) -> None:
        self._window = window
        self.tilt_history:  Deque[float] = deque(maxlen=window)
        self.swing_history: Deque[float] = deque(maxlen=window)
        self.roll_history:  Deque[float] = deque(maxlen=window)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def update(self, landmarks: LandmarksLike) -> None:
        """Append one frame of angles to the history buffers."""
        tilt, swing, roll = compute_angles(landmarks)
        self.tilt_history.append(tilt)
        self.swing_history.append(swing)
        self.roll_history.append(roll)

    def classify(self) -> str:
        """Return the motion label for the current history window."""
        tilt_amp  = self._amplitude(self.tilt_history)
        swing_amp = self._amplitude(self.swing_history)
        phase     = self._phase_offset()

        if tilt_amp < 5.0 and swing_amp < 5.0:
            return "stationary"
        if tilt_amp > 15.0 and swing_amp > 15.0 and phase > 3.0:
            return "circular"
        if swing_amp > tilt_amp * 1.5:
            return "horizontal_scrub"
        if tilt_amp > swing_amp * 1.5:
            return "vertical_stroke"
        return "mixed"

    def reset(self) -> None:
        """Clear all history buffers (call when tracking is lost)."""
        self.tilt_history.clear()
        self.swing_history.clear()
        self.roll_history.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _amplitude(history: Deque[float]) -> float:
        """Peak-to-peak amplitude of a deque; returns 0 if fewer than 5 samples."""
        if len(history) < 5:
            return 0.0
        arr = np.fromiter(history, dtype=np.float64, count=len(history))
        return float(arr.max() - arr.min())

    def _phase_offset(self) -> float:
        """
        Rough lag (in frames) between tilt and swing oscillation.
        A non-zero lag alongside high amplitudes on both axes indicates
        circular brushing motion.
        Returns 0 if there is insufficient history or no signal.
        """
        if len(self.tilt_history) < 10:
            return 0.0

        t = np.asarray(self.tilt_history,  dtype=np.float64)
        s = np.asarray(self.swing_history, dtype=np.float64)
        t = t - t.mean()
        s = s - s.mean()

        # Degenerate: one axis has no signal
        if np.allclose(t, 0) or np.allclose(s, 0):
            return 0.0

        c   = np.correlate(t, s, mode="full")
        lag = int(np.argmax(np.abs(c))) - (len(t) - 1)
        return float(abs(lag))


# ---------------------------------------------------------------------------
# Brush position estimation (tightly coupled to knuckle landmarks)
# ---------------------------------------------------------------------------

class BrushPositionEstimator:
    """
    Estimate the toothbrush position and orientation from hand landmarks.

    Assumption: the brush shaft is held in the fist and runs parallel to the
    knuckle line (index MCP → pinky MCP).  The brush head extends beyond the
    index-finger side of the hand; the handle extends beyond the pinky side.

    The knuckle line defines the brush *axis* in pixel space.
    The wrist vector (wrist → middle MCP) defines the *perpendicular* — how
    far the brush is offset outward from the palm.

    Parameters
    ----------
    head_extend : float
        How many knuckle-line lengths the brush head extends past the
        index MCP.  1.0 ≈ one hand-width beyond the knuckle.
    handle_extend : float
        How many knuckle-line lengths the handle extends past the
        pinky MCP.
    palm_offset : float
        Fraction of the wrist vector length to shift the brush away from
        the palm (toward fingers).  0.0 = brush sits on the knuckle line,
        positive = shifted toward fingertips.
    smooth_frames : int
        Number of frames over which to smooth brush endpoints (reduces
        jitter from noisy landmark detection).
    """

    def __init__(
        self,
        head_extend:   float = 0.6,
        handle_extend: float = 0.3,
        palm_offset:   float = 0.15,
        smooth_frames: int   = 5,
    ) -> None:
        self.head_extend   = head_extend
        self.handle_extend = handle_extend
        self.palm_offset   = palm_offset
        self._smooth_n     = smooth_frames
        self._head_history:   Deque[np.ndarray] = deque(maxlen=smooth_frames)
        self._tail_history:   Deque[np.ndarray] = deque(maxlen=smooth_frames)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, landmarks: LandmarksLike) -> dict:
        """
        Compute the brush geometry for one frame.

        Returns a dict with all the information needed to draw and reason
        about the brush:

            head_pt      : (2,) pixel coords of the brush head (bristle end)
            tail_pt      : (2,) pixel coords of the brush handle end
            axis_vec     : (2,) unit vector along the brush shaft
            knuckle_pts  : (4, 2) pixel coords of MCP joints [5, 9, 13, 17]
            knuckle_mid  : (2,) midpoint of the knuckle line
            angle_deg    : scalar — angle of the brush axis in the image
                           (0° = pointing right, 90° = pointing up)
        """
        lm = as_xyz(landmarks)                      # (21, 3)
        lm2 = lm[:, :2]                             # drop z for pixel math

        # Knuckle landmarks (MCP joints)
        idx_mcp  = lm2[_IDX_INDEX_MCP]
        mid_mcp  = lm2[_IDX_MIDDLE_MCP]
        ring_mcp = lm2[_IDX_RING_MCP]
        pin_mcp  = lm2[_IDX_PINKY_MCP]

        knuckle_pts = np.stack([idx_mcp, mid_mcp, ring_mcp, pin_mcp])

        # Brush axis = direction from pinky MCP → index MCP
        # (head is on the index side — closer to thumb, where bristles are)
        knuckle_vec = idx_mcp - pin_mcp
        knuckle_len = float(np.linalg.norm(knuckle_vec))
        if knuckle_len < 1e-4:
            knuckle_len = 1.0
        axis_unit = knuckle_vec / knuckle_len

        # Wrist vector (perpendicular context — offset brush outward)
        wrist_pt = lm2[_IDX_WRIST]
        wrist_vec = mid_mcp - wrist_pt
        wrist_len = float(np.linalg.norm(wrist_vec))
        if wrist_len < 1e-4:
            offset = np.zeros(2)
        else:
            offset = (wrist_vec / wrist_len) * (wrist_len * self.palm_offset)

        # Knuckle midpoint shifted outward
        knuckle_mid = 0.5 * (idx_mcp + pin_mcp) + offset

        # Brush endpoints
        head_pt = idx_mcp + axis_unit * (knuckle_len * self.head_extend) + offset
        tail_pt = pin_mcp - axis_unit * (knuckle_len * self.handle_extend) + offset

        # Smooth
        self._head_history.append(head_pt)
        self._tail_history.append(tail_pt)
        head_smooth = np.mean(self._head_history, axis=0)
        tail_smooth = np.mean(self._tail_history, axis=0)

        # Angle in image plane
        dx = float(head_smooth[0] - tail_smooth[0])
        dy = float(head_smooth[1] - tail_smooth[1])
        angle_deg = float(np.degrees(np.arctan2(-dy, dx)))  # -dy: screen y is inverted

        return {
            "head_pt":     head_smooth,
            "tail_pt":     tail_smooth,
            "axis_vec":    axis_unit,
            "knuckle_pts": knuckle_pts,
            "knuckle_mid": knuckle_mid,
            "angle_deg":   angle_deg,
        }

    def reset(self) -> None:
        """Clear smoothing history (call when tracking is lost)."""
        self._head_history.clear()
        self._tail_history.clear()


# ---------------------------------------------------------------------------
# Wrist motion (pixel-space) — gate the brushing timer when the hand is frozen
# ---------------------------------------------------------------------------

class WristMotionTracker:
    """
    Track mean per-frame wrist displacement (landmarks in full-image pixels).
    While the buffer is warming up, returns a high speed so the timer does not
    false-pause before we have enough samples.
    """

    def __init__(self, window: int = 12) -> None:
        self._window = window
        self._pts: Deque[np.ndarray] = deque(maxlen=window)

    def update(self, wrist_xy: LandmarksLike) -> None:
        w = np.asarray(wrist_xy, dtype=np.float64).reshape(-1)[:2]
        self._pts.append(w.copy())

    def mean_speed(self) -> float:
        if len(self._pts) < 3:
            return 99.0
        pts = np.stack(self._pts, axis=0)
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        return float(np.mean(d))

    def reset(self) -> None:
        self._pts.clear()


# ---------------------------------------------------------------------------
# Full-hand motion tracker — uses ALL key landmarks, not just the wrist
# ---------------------------------------------------------------------------

# Key landmarks to track: wrist + all MCPs + all fingertips
_MOTION_LANDMARK_INDICES = [
    0,          # wrist
    4,          # thumb tip
    5, 8,       # index MCP, tip
    9, 12,      # middle MCP, tip
    13, 16,     # ring MCP, tip
    17, 20,     # pinky MCP, tip
]


class HandMotionTracker:
    """
    Track per-frame displacement across multiple hand landmarks.

    Unlike WristMotionTracker (which only watches landmark 0), this class
    aggregates motion from wrist, MCP joints, and fingertips.  This catches
    cases where the wrist jiggles slightly from camera noise but the hand
    is truly stationary — and also cases where the wrist is still but the
    fingers are actively moving the brush.

    Returns:
        mean_speed()  – average per-frame displacement across all tracked
                        landmarks (px/frame).  Comparable to WristMotionTracker
                        but more noise-resistant.
        max_landmark_speed() – the fastest single landmark (useful for
                               detecting finger-only motion).
    """

    def __init__(self, window: int = 12) -> None:
        self._window = window
        self._n_pts = len(_MOTION_LANDMARK_INDICES)
        # Store (window, n_pts, 2) ring-buffer of xy positions
        self._history: Deque[np.ndarray] = deque(maxlen=window)

    def update(self, landmarks: LandmarksLike) -> None:
        """Feed one frame of (21, 2+) landmarks."""
        lm = np.asarray(landmarks, dtype=np.float64)
        if lm.ndim == 2:
            lm = lm[:, :2]  # drop z if present
        pts = lm[_MOTION_LANDMARK_INDICES]  # (n_pts, 2)
        self._history.append(pts.copy())

    def mean_speed(self) -> float:
        """Average displacement across all tracked landmarks (px/frame).
        Returns high value while warming up to avoid false pause."""
        if len(self._history) < 3:
            return 99.0
        frames = np.stack(self._history, axis=0)     # (T, n_pts, 2)
        deltas = np.diff(frames, axis=0)              # (T-1, n_pts, 2)
        per_lm = np.linalg.norm(deltas, axis=2)       # (T-1, n_pts)
        return float(np.mean(per_lm))

    def max_landmark_speed(self) -> float:
        """Speed of the fastest-moving tracked landmark (px/frame)."""
        if len(self._history) < 3:
            return 99.0
        frames = np.stack(self._history, axis=0)
        deltas = np.diff(frames, axis=0)
        per_lm = np.linalg.norm(deltas, axis=2)       # (T-1, n_pts)
        mean_per_lm = np.mean(per_lm, axis=0)         # (n_pts,)
        return float(np.max(mean_per_lm))

    def reset(self) -> None:
        self._history.clear()


# ---------------------------------------------------------------------------
# Grip classifier — detect if hand is gripping an object (toothbrush)
# ---------------------------------------------------------------------------

# Fingertip and PIP (proximal interphalangeal) joint indices
_FINGER_TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky
_FINGER_PIPS = [3, 6, 10, 14, 18]   # one joint below the tip
_FINGER_MCPS = [2, 5, 9, 13, 17]    # knuckles (MCP joints)


class GripClassifier:
    """
    Detect whether the hand is in a gripping pose (fingers curled around object).

    When holding a toothbrush:
    - Index, middle, ring, pinky fingertips are CLOSER to wrist than their MCPs
      (fingers curled inward)
    - Thumb may be extended or wrapped

    Returns a confidence score [0, 1] and a boolean.
    Uses temporal smoothing to avoid flicker.
    """

    def __init__(self, smooth_frames: int = 8, threshold: float = 0.5) -> None:
        self._threshold = threshold
        self._history: Deque[float] = deque(maxlen=smooth_frames)

    def update(self, landmarks: LandmarksLike) -> Tuple[bool, float]:
        """
        Returns (is_gripping, confidence).
        confidence is temporally smoothed.
        """
        lm = as_xyz(landmarks)[:, :2]  # pixel coords, drop z
        wrist = lm[_IDX_WRIST]

        curled = 0
        total = 4  # index, middle, ring, pinky (skip thumb — ambiguous)

        for i in range(1, 5):  # fingers 1-4 (skip thumb)
            tip = lm[_FINGER_TIPS[i]]
            mcp = lm[_FINGER_MCPS[i]]
            # Curled = tip closer to wrist than MCP
            tip_dist = float(np.linalg.norm(tip - wrist))
            mcp_dist = float(np.linalg.norm(mcp - wrist))
            if tip_dist < mcp_dist * 1.15:  # 15% margin
                curled += 1

        # Also check: fingertips cluster together (gripping = tight spread)
        tips = lm[[8, 12, 16, 20]]  # index-pinky tips
        tip_spread = float(np.std(np.linalg.norm(tips - tips.mean(axis=0), axis=1)))
        knuckles = lm[[5, 9, 13, 17]]
        knuckle_spread = float(np.std(np.linalg.norm(knuckles - knuckles.mean(axis=0), axis=1)))
        # When gripping: tips are tighter than knuckles
        spread_ratio = tip_spread / (knuckle_spread + 1e-6)

        # Score: curl dominates, spread ratio is secondary
        curl_score = curled / total
        spread_score = max(0.0, 1.0 - spread_ratio) if spread_ratio < 1.5 else 0.0
        raw_conf = 0.7 * curl_score + 0.3 * spread_score

        self._history.append(raw_conf)
        smoothed = float(np.mean(self._history))
        return smoothed >= self._threshold, smoothed

    def reset(self) -> None:
        self._history.clear()


def expand_bbox_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_w: int,
    frame_h: int,
    margin: float = 0.45,
) -> Tuple[int, int, int, int]:
    """Expand an axis-aligned box by margin fraction (for CNN ROI)."""
    bw = x2 - x1
    bh = y2 - y1
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw *= 1.0 + 2.0 * margin
    bh *= 1.0 + 2.0 * margin
    nx1 = int(max(0, cx - bw / 2))
    ny1 = int(max(0, cy - bh / 2))
    nx2 = int(min(frame_w, cx + bw / 2))
    ny2 = int(min(frame_h, cy + bh / 2))
    return nx1, ny1, max(1, nx2 - nx1), max(1, ny2 - ny1)


def brush_bbox_overlaps_hand(
    bbox: Tuple[int, int, int, int],
    hx1: int,
    hy1: int,
    hx2: int,
    hy2: int,
    min_iou: float = 0.02,
) -> bool:
    """True if the brush box is plausibly at the hand (IoU or center-in-hand)."""
    xi, yi, wi, hi = bbox
    xa1, ya1, xa2, ya2 = xi, yi, xi + wi, yi + hi
    ix1 = max(xa1, hx1)
    iy1 = max(ya1, hy1)
    ix2 = min(xa2, hx2)
    iy2 = min(ya2, hy2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return False
    union = (xa2 - xa1) * (ya2 - ya1) + (hx2 - hx1) * (hy2 - hy1) - inter + 1e-6
    iou = inter / union
    cx = xi + wi * 0.5
    cy = yi + hi * 0.5
    center_in = hx1 <= cx <= hx2 and hy1 <= cy <= hy2
    return iou >= min_iou or center_in
