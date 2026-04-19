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
palm_facing(landmarks, handed)   -> ('palm' | 'back', score)
classify_tooth_zone(landmarks)   -> (jaw, side, surface)
BrushingMotionClassifier         -> sliding-window motion label
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Sequence, Tuple, Union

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
# PIP (second knuckle) joints — these curl around a held brush handle,
# so the line through them is a better proxy for the brush axis than
# the MCP (first-knuckle) line on the back of the hand.
_IDX_INDEX_PIP  = 6
_IDX_MIDDLE_PIP = 10
_IDX_RING_PIP   = 14
_IDX_PINKY_PIP  = 18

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
# Palm vs back-of-hand orientation
# ---------------------------------------------------------------------------

def palm_facing(
    landmarks: LandmarksLike,
    handedness: str = "R",
) -> Tuple[str, float]:
    """
    Decide whether the palm or the back of the hand is facing the camera.

    Uses the signed area of the triangle (wrist, index_mcp, pinky_mcp) in
    the image plane.  For a right hand in a mirrored selfie frame the index
    MCP sits left of the pinky MCP when the palm faces the camera, so the
    signed cross product flips sign between palm-view and back-view.  The
    sign is inverted for a left hand.

    Parameters
    ----------
    landmarks : (21, 2|3) landmarks in image pixel coords.
    handedness : 'L' or 'R'.  Pass the value already corrected for any
        horizontal image flip (same string rendered on the HUD).

    Returns
    -------
    (label, score) : ('palm' | 'back', float)
        ``score`` is the absolute signed-area magnitude normalised by the
        squared hand length — useful as a confidence / gate to ignore
        ambiguous edge-on frames.
    """
    lm = as_xyz(landmarks)[:, :2]
    v_idx = lm[_IDX_INDEX_MCP] - lm[_IDX_WRIST]
    v_pky = lm[_IDX_PINKY_MCP] - lm[_IDX_WRIST]
    cross_z = float(v_idx[0] * v_pky[1] - v_idx[1] * v_pky[0])

    hand_len_sq = float(np.sum((lm[_IDX_MIDDLE_MCP] - lm[_IDX_WRIST]) ** 2))
    score = abs(cross_z) / hand_len_sq if hand_len_sq > 1e-6 else 0.0

    sign = 1.0 if handedness == "R" else -1.0
    oriented = cross_z * sign
    return ("palm" if oriented > 0.0 else "back"), score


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

def _pip_axis(lm2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Principal direction and centroid of the PIP knuckle line
    (landmarks 6, 10, 14, 18).  Fitted by PCA so it is robust to
    individual joints that drift laterally when the fingers curl
    around the brush handle.  Orientation is aligned so the axis
    points from the pinky side toward the index side.
    """
    pts = np.stack([
        lm2[_IDX_INDEX_PIP],
        lm2[_IDX_MIDDLE_PIP],
        lm2[_IDX_RING_PIP],
        lm2[_IDX_PINKY_PIP],
    ])
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = centered.T @ centered
    _, eigvecs = np.linalg.eigh(cov)
    axis_unit = eigvecs[:, -1]
    ref = lm2[_IDX_INDEX_PIP] - lm2[_IDX_PINKY_PIP]
    if float(axis_unit @ ref) < 0.0:
        axis_unit = -axis_unit
    return axis_unit.astype(np.float64), centroid.astype(np.float64)


# PIP-spread ratio below which we consider the hand to be edge-on
# (pinky side facing the camera).  Calibrated for a right-handed user:
# back-of-hand view gives ~0.7–0.9, edge-on gives ~0.2–0.45.
_SIDE_SPAN_THRESHOLD = 0.55


def classify_tooth_zone(
    landmarks: LandmarksLike,
    image_size: Optional[Tuple[int, int]] = None,
) -> Tuple[str, str, str]:
    """
    Map the current hand pose to one of four tooth zones
    (UL / UR / LL / LR) using landmark-visibility geometry.

    Assumes a right-handed user holding the brush in the right hand.

    Side (left_molars vs right_molars)
    ----------------------------------
    When brushing the LEFT side of the mouth the back of the hand faces
    the camera, so the PIP knuckle line (landmarks 6 → 18) is fanned out
    across the image and its span is comparable to the wrist→middle-MCP
    length.  When brushing the RIGHT side the hand rotates so the pinky
    edge faces the camera and that same PIP line collapses — fingers
    stack behind one another in projection.

    Decision:
        span_ratio = ‖lm[6] - lm[18]‖ / ‖lm[9] - lm[0]‖
        span_ratio ≥ 0.55  → back-of-hand view → left_molars
        span_ratio <  0.55 → edge-on view       → right_molars

    Jaw (upper vs lower)
    --------------------
    LEFT side: landmarks 6 and 5 sit higher on the screen than 18 and 17
    when the brush head is angled up toward the upper arch.  We use the
    combined y-delta (6→18 and 5→17) as a signed score.

    RIGHT side: dedicated rule not yet defined — fall back to the same
    y-delta comparison for now.  Will be revisited.

    Parameters
    ----------
    landmarks : (21, 2|3) landmarks in full-image pixel coords.
    image_size : accepted for signature compatibility; unused.

    Returns
    -------
    (jaw, side, surface) : tuple of str
        jaw     ∈ {'upper', 'lower'}
        side    ∈ {'left_molars', 'right_molars'}
        surface == 'outer' (kept in the tuple for API compatibility)
    """
    del image_size  # unused, kept for backward-compatible signature

    lm = as_xyz(landmarks)
    lm2 = lm[:, :2]

    hand_len = float(np.linalg.norm(lm2[_IDX_MIDDLE_MCP] - lm2[_IDX_WRIST]))
    if hand_len < 1e-3:
        return "upper", "right_molars", "outer"

    pip_span = float(np.linalg.norm(lm2[_IDX_INDEX_PIP] - lm2[_IDX_PINKY_PIP]))
    span_ratio = pip_span / hand_len
    side = "left_molars" if span_ratio >= _SIDE_SPAN_THRESHOLD else "right_molars"

    # Screen-y grows downward, so a landmark "higher" on screen has the
    # smaller y.  When 6 is higher than 18 (and 5 higher than 17) the
    # brush head is angled up → upper jaw.
    y_delta = (
        (float(lm2[_IDX_PINKY_PIP][1]) - float(lm2[_IDX_INDEX_PIP][1]))
        + (float(lm2[_IDX_PINKY_MCP][1]) - float(lm2[_IDX_INDEX_MCP][1]))
    )
    jaw = "upper" if y_delta > 0.0 else "lower"

    return jaw, side, "outer"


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
        head_extend:   float = 1.5,
        handle_extend: float = 0.8,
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
            knuckle_pts  : (4, 2) pixel coords of PIP joints [6, 10, 14, 18]
            knuckle_mid  : (2,) centroid of the PIP line, shifted laterally
            angle_deg    : scalar — angle of the brush axis in the image
                           (0° = pointing right, 90° = pointing up)
        """
        lm = as_xyz(landmarks)                      # (21, 3)
        lm2 = lm[:, :2]                             # drop z for pixel math

        # PIP landmarks (second knuckles — these wrap around the brush
        # handle, so the line through them is parallel to the brush axis).
        idx_pip  = lm2[_IDX_INDEX_PIP]
        mid_pip  = lm2[_IDX_MIDDLE_PIP]
        ring_pip = lm2[_IDX_RING_PIP]
        pin_pip  = lm2[_IDX_PINKY_PIP]

        knuckle_pts = np.stack([idx_pip, mid_pip, ring_pip, pin_pip])

        # Brush axis via PCA of the four PIP points.
        axis_unit, pip_centroid = _pip_axis(lm2)
        knuckle_len = float(np.linalg.norm(idx_pip - pin_pip))
        if knuckle_len < 1e-4:
            knuckle_len = 1.0

        # Lateral displacement: perpendicular to the axis, in the
        # wrist → fingertips direction.  The brush does not sit on the
        # PIP line itself — it runs parallel to it, offset toward the
        # fingertip side of the grip.
        wrist_pt = lm2[_IDX_WRIST]
        wrist_vec = lm2[_IDX_MIDDLE_MCP] - wrist_pt
        wrist_len = float(np.linalg.norm(wrist_vec))
        if wrist_len < 1e-4:
            offset = np.zeros(2)
        else:
            wrist_unit = wrist_vec / wrist_len
            perp = wrist_unit - axis_unit * float(wrist_unit @ axis_unit)
            perp_len = float(np.linalg.norm(perp))
            if perp_len < 1e-4:
                offset = np.zeros(2)
            else:
                offset = (perp / perp_len) * (wrist_len * self.palm_offset)

        knuckle_mid = pip_centroid + offset

        # Brush endpoints: head past index side, tail past pinky side
        head_pt = idx_pip + axis_unit * (knuckle_len * self.head_extend) + offset
        tail_pt = pin_pip - axis_unit * (knuckle_len * self.handle_extend) + offset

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
