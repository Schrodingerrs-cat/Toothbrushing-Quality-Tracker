"""
v3 tracking state machine with temporal confidence smoothing,
detection confirmation, bbox sanity checks, and jump rejection.

States:
  SEARCHING  - detector tries to acquire object
  TRACKING   - tracker runs, detector refreshes periodically/adaptively

Transitions:
  SEARCHING -> TRACKING: N consecutive accepted CNN detections
  TRACKING -> SEARCHING: M consecutive failures/low-confidence frames
"""


class TrackingStateMachine:
    """
    Manages state transitions between SEARCHING and TRACKING.
    Includes temporal confidence smoothing and post-processing filters.
    """

    SEARCHING = "searching"
    TRACKING = "tracking"

    def __init__(
        self,
        # Temporal smoothing
        ema_alpha=0.3,
        # State transition thresholds
        confirm_frames=3,
        drop_frames=5,
        # Confidence thresholds
        confirm_conf_threshold=0.75,
        tracking_conf_threshold=0.4,
        # Bbox sanity (fraction of frame dimensions)
        min_bbox_frac=0.02,
        max_bbox_frac=0.6,
        # Jump rejection (fraction of frame dimension)
        max_jump_frac=0.3,
    ):
        self.ema_alpha = ema_alpha
        self.confirm_frames = confirm_frames
        self.drop_frames = drop_frames
        self.confirm_conf_threshold = confirm_conf_threshold
        self.tracking_conf_threshold = tracking_conf_threshold
        self.min_bbox_frac = min_bbox_frac
        self.max_bbox_frac = max_bbox_frac
        self.max_jump_frac = max_jump_frac

        self.state = self.SEARCHING
        self.smoothed_conf = 0.0
        self._consecutive_good = 0
        self._consecutive_bad = 0
        self._last_accepted_bbox = None

    @property
    def is_tracking(self):
        return self.state == self.TRACKING

    def update_confidence(self, raw_conf):
        """Apply EMA smoothing to raw confidence."""
        self.smoothed_conf = self.ema_alpha * raw_conf + (1 - self.ema_alpha) * self.smoothed_conf
        return self.smoothed_conf

    def check_bbox_sanity(self, bbox, frame_w, frame_h):
        """
        Reject bbox that is implausibly small or large.
        Returns True if bbox passes sanity check.
        """
        if bbox is None:
            return False
        x, y, w, h = bbox
        min_dim = min(frame_w, frame_h)
        if w < min_dim * self.min_bbox_frac or h < min_dim * self.min_bbox_frac:
            return False
        if w > frame_w * self.max_bbox_frac or h > frame_h * self.max_bbox_frac:
            return False
        if w <= 0 or h <= 0:
            return False
        return True

    def check_jump(self, bbox, frame_w, frame_h):
        """
        Reject detection that jumps too far from previous accepted position.
        Returns True if no jump or first detection.
        """
        if self._last_accepted_bbox is None or bbox is None:
            return True
        x1, y1, w1, h1 = self._last_accepted_bbox
        x2, y2, w2, h2 = bbox
        cx1, cy1 = x1 + w1 / 2, y1 + h1 / 2
        cx2, cy2 = x2 + w2 / 2, y2 + h2 / 2
        max_jump = max(frame_w, frame_h) * self.max_jump_frac
        dist = ((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5
        return dist <= max_jump

    def process(self, bbox, raw_conf, frame_w, frame_h):
        """
        Process a detection result through the state machine.
        Returns (accepted_bbox, smoothed_conf, state, accepted).
        """
        smoothed = self.update_confidence(raw_conf)
        sane = self.check_bbox_sanity(bbox, frame_w, frame_h)
        no_jump = self.check_jump(bbox, frame_w, frame_h) if self.state == self.TRACKING else True

        if self.state == self.SEARCHING:
            # Use raw_conf for confirmation counting (responsive acquisition),
            # smoothed_conf is for maintenance during tracking.
            if bbox is not None and sane and raw_conf >= self.confirm_conf_threshold:
                self._consecutive_good += 1
                self._consecutive_bad = 0
            else:
                self._consecutive_good = 0
                self._consecutive_bad += 1

            if self._consecutive_good >= self.confirm_frames:
                self.state = self.TRACKING
                self._last_accepted_bbox = bbox
                self._consecutive_bad = 0
                return bbox, smoothed, self.state, True

            return None, smoothed, self.state, False

        else:  # TRACKING
            accepted = (
                bbox is not None
                and sane
                and no_jump
                and smoothed >= self.tracking_conf_threshold
            )

            if accepted:
                self._consecutive_good += 1
                self._consecutive_bad = 0
                self._last_accepted_bbox = bbox
                return bbox, smoothed, self.state, True
            else:
                self._consecutive_good = 0
                self._consecutive_bad += 1
                if self._consecutive_bad >= self.drop_frames:
                    self.state = self.SEARCHING
                    self._consecutive_good = 0
                    self._last_accepted_bbox = None
                    self.smoothed_conf = 0.0
                    return None, smoothed, self.state, False
                # Still tracking but rejected this frame — return predicted/last bbox
                return self._last_accepted_bbox, smoothed, self.state, False

    def reset(self):
        self.state = self.SEARCHING
        self.smoothed_conf = 0.0
        self._consecutive_good = 0
        self._consecutive_bad = 0
        self._last_accepted_bbox = None
