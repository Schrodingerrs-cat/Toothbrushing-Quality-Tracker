"""
v3 Pi Tracking Pipeline — CNN-only mode.

Runs CNN every frame with Kalman smoothing. No classical tracker needed.
Designed for MobileNetV3-Small 160x160 on RPi Zero 2W (~30+ FPS with TFLite).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import time
import numpy as np
from tracking.detector import CNNDetector
from tracking.frame_diff import FrameDiffROI
from tracking.kalman_tracker import BBoxKalmanFilter
from tracking.state_machine import TrackingStateMachine


class TrackingPipeline:
    def __init__(
        self,
        model_path,
        img_size=160,
        confidence_threshold=0.3,
        # State machine params
        confirm_frames=1,
        drop_frames=5,
        ema_alpha=0.3,
        # Kalman filter
        use_kalman=True,
        # Grayscale preprocessing (must match training)
        grayscale=True,
        # Face gating
        use_face_gate=True,
        face_detect_interval=15,
    ):
        self.detector = CNNDetector(model_path, img_size=img_size, grayscale=grayscale)
        self.frame_diff = FrameDiffROI()
        self.kalman = BBoxKalmanFilter() if use_kalman else None
        self.conf_threshold = confidence_threshold

        # State machine
        self.state_machine = TrackingStateMachine(
            ema_alpha=ema_alpha,
            confirm_frames=confirm_frames,
            drop_frames=drop_frames,
            confirm_conf_threshold=confidence_threshold,
            tracking_conf_threshold=max(0.15, confidence_threshold * 0.5),
        )

        # Face detection gating
        self.use_face_gate = use_face_gate
        self.face_detect_interval = face_detect_interval
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        ) if use_face_gate else None
        self._cached_face_box = None
        self._face_frame_counter = 0

        # Internal bookkeeping
        self.frames_since_detection = 0
        self.last_bbox = None

        # Timing
        self.last_inference_ms = 0.0
        self.last_total_ms = 0.0

        self.stats = {
            "cnn": 0, "frame_diff": 0, "failures": 0,
            "kalman_predictions": 0, "state_transitions": 0,
            "frames_processed": 0, "face_detected": 0, "face_missed": 0,
        }

    def _detect_face(self, frame):
        """Run Haar cascade, cached every N frames."""
        self._face_frame_counter += 1
        if self._face_frame_counter % self.face_detect_interval == 0 or self._cached_face_box is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
            if len(faces) > 0:
                self._cached_face_box = tuple(max(faces, key=lambda b: b[2] * b[3]))
            else:
                self._cached_face_box = None
        return self._cached_face_box

    def _get_face_roi(self, face_box, frame_h, frame_w):
        """Expand face box into a search ROI (lower 60% of face + margin below for hand)."""
        fx, fy, fw, fh = face_box
        # Focus on lower face (mouth area) with generous margin
        roi_y = max(0, fy + int(fh * 0.4))
        roi_h = min(frame_h - roi_y, int(fh * 0.9))
        roi_x = max(0, fx - int(fw * 0.3))
        roi_w = min(frame_w - roi_x, int(fw * 1.6))
        return (roi_x, roi_y, roi_w, roi_h)

    def _bbox_in_face_region(self, bbox, face_box, frame_h, frame_w):
        """Check if detected bbox center is within expanded face region."""
        if face_box is None or bbox is None:
            return False
        bx, by, bw, bh = bbox
        cx, cy = bx + bw // 2, by + bh // 2
        fx, fy, fw, fh = face_box
        margin_x = int(fw * 0.5)
        margin_y = int(fh * 0.3)
        return (fx - margin_x <= cx <= fx + fw + margin_x and
                fy <= cy <= fy + fh + margin_y)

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

    def process_frame(self, frame):
        """
        Returns (bbox, confidence, method).
        method in ('cnn', 'kalman', 'frame_diff', 'none').
        """
        t_start = time.perf_counter()
        h, w = frame.shape[:2]
        self.frames_since_detection += 1
        self.stats["frames_processed"] += 1
        prev_state = self.state_machine.state

        # Face gating — no face means no detection
        face_box = None
        if self.use_face_gate and self._face_cascade is not None:
            face_box = self._detect_face(frame)
            if face_box is None:
                self.stats["face_missed"] += 1
                self.stats["failures"] += 1
                self._check_state_transition(prev_state)
                # Feed None into state machine so it can transition to SEARCHING
                self.state_machine.process(None, 0.0, w, h)
                self.last_total_ms = (time.perf_counter() - t_start) * 1000.0
                self.last_inference_ms = 0.0
                return None, 0.0, "no_face"
            self.stats["face_detected"] += 1

        # CNN every frame — use face ROI when searching, track ROI when tracking
        if self.state_machine.is_tracking and self.last_bbox is not None:
            lx, ly, lw, lh = self.last_bbox
            margin = int(max(lw, lh) * 0.5)
            roi_x = max(0, lx - margin)
            roi_y = max(0, ly - margin)
            roi_w = min(w - roi_x, lw + 2 * margin)
            roi_h = min(h - roi_y, lh + 2 * margin)
            bbox, conf = self.detector.detect(frame, roi=(roi_x, roi_y, roi_w, roi_h))
        elif face_box is not None:
            # Use face ROI for initial search instead of full frame
            face_roi = self._get_face_roi(face_box, h, w)
            bbox, conf = self.detector.detect(frame, roi=face_roi)
        else:
            bbox, conf = self._detect_fullframe_multiscale(frame)

        self.last_inference_ms = self.detector.last_inference_ms

        # Reject detections outside face region
        if self.use_face_gate and face_box is not None and bbox is not None:
            if not self._bbox_in_face_region(bbox, face_box, h, w):
                bbox, conf = None, 0.0

        # Process through state machine
        result_bbox, smoothed, state, accepted = self.state_machine.process(
            bbox, conf, w, h
        )

        if accepted and result_bbox is not None:
            self.frame_diff.set_last_bbox(result_bbox)
            if self.kalman:
                result_bbox = self.kalman.predict_and_update(result_bbox)
            self.last_bbox = result_bbox
            self.frames_since_detection = 0
            self.stats["cnn"] += 1
            self._check_state_transition(prev_state)
            self.last_total_ms = (time.perf_counter() - t_start) * 1000.0
            return result_bbox, smoothed, "cnn"

        # CNN failed this frame
        self.stats["failures"] += 1
        roi_hint = self.frame_diff.update(frame)
        if roi_hint is not None:
            self.stats["frame_diff"] += 1
        self._check_state_transition(prev_state)

        # Kalman prediction as fallback
        if self.kalman and self.kalman.initialized:
            pred_bbox = self.kalman.predict()
            self.stats["kalman_predictions"] += 1
            self.last_total_ms = (time.perf_counter() - t_start) * 1000.0
            return pred_bbox, smoothed, "kalman"

        self.last_total_ms = (time.perf_counter() - t_start) * 1000.0
        return None, smoothed, "none"

    def _check_state_transition(self, prev_state):
        if self.state_machine.state != prev_state:
            self.stats["state_transitions"] += 1
            if self.state_machine.state == TrackingStateMachine.SEARCHING:
                if self.kalman:
                    self.kalman.reset()

    def reset(self):
        self.frame_diff.prev_gray = None
        self.frame_diff.last_bbox = None
        self.state_machine.reset()
        if self.kalman:
            self.kalman.reset()
        self.frames_since_detection = 0
        self.last_bbox = None
