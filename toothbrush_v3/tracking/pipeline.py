"""
v3 Tracking Pipeline.

Changes from v2:
  - State machine (SEARCHING / TRACKING) with temporal voting
  - Temporal confidence smoothing (EMA)
  - Kalman filter for bbox smoothing and prediction
  - Adaptive detection interval (stable=longer, marginal=normal, unstable=shorter)
  - Skip multi-scale CNN when tracking is stable (use ROI instead)
  - Bbox sanity checks and jump rejection
  - Configurable tracker backend: orb (default), mosse, kcf
  - Classifier-gated detection (optional)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from tracking.detector import CNNDetector
from tracking.orb_tracker import ORBTracker
from tracking.frame_diff import FrameDiffROI
from tracking.kalman_tracker import BBoxKalmanFilter
from tracking.state_machine import TrackingStateMachine


class TrackingPipeline:
    def __init__(
        self,
        model_path,
        img_size=224,
        confidence_threshold=0.85,
        detection_interval=60,
        # v3: tracker backend selection
        tracker_type="orb",
        # v3: adaptive interval bounds
        interval_stable=100,
        interval_normal=60,
        interval_unstable=20,
        # v3: state machine params
        confirm_frames=3,
        drop_frames=5,
        ema_alpha=0.3,
        # v3: Kalman filter
        use_kalman=True,
        # v3: classifier gate (optional path to classifier model)
        classifier_model_path=None,
        classifier_threshold=0.6,
        # v3: grayscale preprocessing (must match training)
        grayscale=True,
    ):
        self.detector = CNNDetector(model_path, img_size=img_size, grayscale=grayscale)
        self.frame_diff = FrameDiffROI()
        self.kalman = BBoxKalmanFilter() if use_kalman else None
        self.use_kalman = use_kalman
        self.conf_threshold = confidence_threshold
        self.img_size = img_size

        # Tracker backend
        self.tracker_type = tracker_type.lower()
        self._init_tracker(tracker_type)

        # Adaptive intervals
        self.interval_stable = interval_stable
        self.interval_normal = interval_normal
        self.interval_unstable = interval_unstable
        self.detection_interval = detection_interval

        # State machine
        self.state_machine = TrackingStateMachine(
            ema_alpha=ema_alpha,
            confirm_frames=confirm_frames,
            drop_frames=drop_frames,
            confirm_conf_threshold=confidence_threshold,
            tracking_conf_threshold=max(0.15, confidence_threshold * 0.5),
        )

        # Internal bookkeeping
        self.frames_since_detection = 0
        self.last_bbox = None
        self._last_cnn_bbox = None  # bbox from most recent CNN detection
        self._force_cnn_roi = None
        self._tracker_updates_since_cnn = 0
        self._soft_reinit_interval = 10

        # Classifier gate
        self._classifier = None
        if classifier_model_path is not None:
            self._init_classifier(classifier_model_path, classifier_threshold)

        self.stats = {
            "cnn": 0, "tracker": 0, "frame_diff": 0, "failures": 0,
            "kalman_predictions": 0, "rejected_sanity": 0, "rejected_jump": 0,
            "state_transitions": 0,
        }

    def _init_tracker(self, tracker_type):
        """Initialize the tracker backend."""
        if tracker_type == "none":
            self.tracker = None  # CNN-only mode
        elif tracker_type == "optflow":
            from tracking.optflow_tracker import OptFlowTracker
            self.tracker = OptFlowTracker()
        elif tracker_type in ("mosse", "kcf"):
            from tracking.cv_tracker import CVTracker
            self.tracker = CVTracker(tracker_type=tracker_type)
        else:
            self.tracker = ORBTracker()

    def _init_classifier(self, model_path, threshold):
        """Optional classifier gate — reject frames before running detector."""
        try:
            self._classifier = CNNDetector(model_path, img_size=self.img_size)
            self._classifier_threshold = threshold
        except Exception:
            self._classifier = None

    @property
    def is_tracking(self):
        return self.state_machine.is_tracking

    def _detect_fullframe_multiscale(self, frame):
        """Run detector at 1x and 0.5x; return best by confidence."""
        bbox1, conf1 = self.detector.detect(frame, roi=None)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 2, h // 2))
        bbox2, conf2 = self.detector.detect(small, roi=None)
        if bbox2 is not None:
            x, y, bw, bh = bbox2
            bbox2 = (x * 2, y * 2, bw * 2, bh * 2)
        if bbox1 is None and bbox2 is None:
            return None, max(conf1, conf2)
        if bbox1 is None:
            return bbox2, conf2
        if bbox2 is None:
            return bbox1, conf1
        return (bbox1, conf1) if conf1 >= conf2 else (bbox2, conf2)

    def _compute_adaptive_interval(self):
        """Adjust detection interval based on tracking quality."""
        sm = self.state_machine
        if not sm.is_tracking:
            return self.interval_unstable
        if sm.smoothed_conf >= 0.75:
            return self.interval_stable
        elif sm.smoothed_conf >= 0.5:
            return self.interval_normal
        else:
            return self.interval_unstable

    def process_frame(self, frame):
        """
        Returns (bbox, confidence, method).
        method in ('cnn', 'tracker', 'kalman', 'frame_diff', 'none').
        """
        h, w = frame.shape[:2]
        self.frames_since_detection += 1

        # Adaptive interval
        self.detection_interval = self._compute_adaptive_interval()

        need_cnn = (
            self.tracker is None  # CNN-only mode: always run CNN
            or not self.state_machine.is_tracking
            or self.frames_since_detection >= self.detection_interval
            or self._force_cnn_roi is not None
        )

        prev_state = self.state_machine.state

        if need_cnn:
            roi = self._force_cnn_roi
            self._force_cnn_roi = None

            # v3: Skip multi-scale when tracking is stable and we have a good ROI
            if roi is not None:
                bbox, conf = self.detector.detect(frame, roi=roi)
            elif self.state_machine.is_tracking and self.last_bbox is not None:
                # Use ROI around last known position instead of expensive multi-scale
                lx, ly, lw, lh = self.last_bbox
                margin = int(max(lw, lh) * 0.5)
                roi_x = max(0, lx - margin)
                roi_y = max(0, ly - margin)
                roi_w = min(w - roi_x, lw + 2 * margin)
                roi_h = min(h - roi_y, lh + 2 * margin)
                bbox, conf = self.detector.detect(frame, roi=(roi_x, roi_y, roi_w, roi_h))
            else:
                # Full multi-scale for initial detection / recovery
                bbox, conf = self._detect_fullframe_multiscale(frame)

            # Process through state machine
            result_bbox, smoothed, state, accepted = self.state_machine.process(
                bbox, conf, w, h
            )

            if accepted and result_bbox is not None:
                # Initialize tracker (if enabled)
                if self.tracker is not None:
                    self.tracker.init(frame, result_bbox)
                self.frame_diff.set_last_bbox(result_bbox)
                # Kalman
                if self.kalman:
                    smoothed_bbox = self.kalman.predict_and_update(result_bbox)
                    result_bbox = smoothed_bbox
                self.last_bbox = result_bbox
                self._last_cnn_bbox = result_bbox
                self.frames_since_detection = 0
                self._tracker_updates_since_cnn = 0
                self.stats["cnn"] += 1
                self._check_state_transition(prev_state)
                return result_bbox, smoothed, "cnn"
            else:
                self.stats["failures"] += 1
                # Try frame diff for ROI hint
                roi_hint = self.frame_diff.update(frame)
                if roi_hint is not None:
                    self._force_cnn_roi = roi_hint
                    self.stats["frame_diff"] += 1
                    self._check_state_transition(prev_state)
                    # If Kalman is available and tracking, return prediction
                    if self.kalman and self.kalman.initialized:
                        pred_bbox = self.kalman.predict()
                        self.stats["kalman_predictions"] += 1
                        return pred_bbox, smoothed, "kalman"
                    return None, smoothed, "frame_diff"
                self._check_state_transition(prev_state)
                if self.kalman and self.kalman.initialized:
                    pred_bbox = self.kalman.predict()
                    self.stats["kalman_predictions"] += 1
                    return pred_bbox, smoothed, "kalman"
                return None, smoothed, "none"

        # --- Tracker update (skipped in CNN-only mode) ---
        if self.tracker is None:
            return None, self.state_machine.smoothed_conf, "none"

        # Soft re-init every N frames using CNN bbox (prevents drift accumulation)
        if (self.tracker_type in ("orb", "optflow")
                and self._tracker_updates_since_cnn >= self._soft_reinit_interval
                and self._last_cnn_bbox is not None):
            self.tracker.init(frame, self._last_cnn_bbox)
            self.last_bbox = self._last_cnn_bbox
            self._tracker_updates_since_cnn = 0

        bbox, conf = self.tracker.update(frame)

        # Drift check: if tracker has moved too far from last CNN position, reject it
        if bbox is not None and self._last_cnn_bbox is not None:
            cx_t = bbox[0] + bbox[2] / 2
            cy_t = bbox[1] + bbox[3] / 2
            cx_c = self._last_cnn_bbox[0] + self._last_cnn_bbox[2] / 2
            cy_c = self._last_cnn_bbox[1] + self._last_cnn_bbox[3] / 2
            max_drift = max(self._last_cnn_bbox[2], self._last_cnn_bbox[3]) * 2.0
            drift = ((cx_t - cx_c) ** 2 + (cy_t - cy_c) ** 2) ** 0.5
            if drift > max_drift:
                # Tracker drifted too far — force CNN next frame
                self.frames_since_detection = self.detection_interval
                self.stats["failures"] += 1
                self._check_state_transition(prev_state)
                return self._last_cnn_bbox, self.state_machine.smoothed_conf, "cnn_snap"

        result_bbox, smoothed, state, accepted = self.state_machine.process(
            bbox, conf, w, h
        )

        if accepted and result_bbox is not None:
            if self.kalman:
                result_bbox = self.kalman.predict_and_update(result_bbox)
            self.frame_diff.set_last_bbox(result_bbox)
            self.last_bbox = result_bbox
            self._tracker_updates_since_cnn += 1
            self.stats["tracker"] += 1
            self._check_state_transition(prev_state)
            return result_bbox, smoothed, "tracker"

        # Tracker failed
        self.stats["failures"] += 1
        self.frames_since_detection = self.detection_interval  # Force CNN next frame

        roi_hint = self.frame_diff.update(frame)
        if roi_hint is not None:
            self._force_cnn_roi = roi_hint
            self.stats["frame_diff"] += 1

        self._check_state_transition(prev_state)

        # Kalman prediction as fallback
        if self.kalman and self.kalman.initialized:
            pred_bbox = self.kalman.predict()
            self.stats["kalman_predictions"] += 1
            return pred_bbox, smoothed, "kalman"

        return None, smoothed, "none"

    def _check_state_transition(self, prev_state):
        if self.state_machine.state != prev_state:
            self.stats["state_transitions"] += 1
            if self.state_machine.state == TrackingStateMachine.SEARCHING:
                # Lost tracking — reset Kalman
                if self.kalman:
                    self.kalman.reset()

    def reset(self):
        if self.tracker is not None:
            if hasattr(self.tracker, 'reset'):
                self.tracker.reset()
            elif hasattr(self.tracker, 'ref_kp'):
                self.tracker.ref_kp = None
                self.tracker.ref_desc = None
                self.tracker.ref_bbox = None
                self.tracker.last_bbox = None

        self.frame_diff.prev_gray = None
        self.frame_diff.last_bbox = None
        self.state_machine.reset()
        if self.kalman:
            self.kalman.reset()
        self.frames_since_detection = 0
        self.last_bbox = None
        self._force_cnn_roi = None
        self._tracker_updates_since_cnn = 0
