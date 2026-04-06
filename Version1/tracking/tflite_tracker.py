"""
TensorFlow Lite tracker for Raspberry Pi.
Uses ORB feature matching instead of template matching for robust tracking
across direction changes, motion blur, and partial occlusion.

Drop-in replacement for the original tflite_tracker.py.
Interface unchanged: process_frame() returns (bbox, confidence, method)
"""

import cv2
import numpy as np


class TFLiteBrushTracker:
    def __init__(
        self,
        model_path,
        confidence_threshold=0.85,
        detection_interval=60,
        img_size=416,
        # ORB tuning
        orb_n_features=300,          # Max keypoints to detect in brush ROI
        orb_match_ratio=0.75,        # Lowe's ratio test threshold (lower = stricter)
        orb_min_matches=8,           # Minimum good matches to consider tracking valid
        orb_search_margin=0.8,       # Search region = bbox * (1 + margin) on each side
    ):
        """
        TFLite-based tracker with ORB feature tracking.

        ORB replaces template matching because:
        - Template matching does pixel correlation → breaks on direction change / motion blur
        - ORB matches geometric keypoints (brush head edges/corners) → stable across appearance changes
        - ORB handles partial occlusion: matched on visible keypoints only
        - ORB naturally handles scale/rotation changes within reason

        Args:
            orb_n_features:    More features = more robust but slower. 300 is good for Pi.
            orb_match_ratio:   Lowe's ratio test. 0.75 is standard. Lower = fewer but better matches.
            orb_min_matches:   How many good descriptor matches needed to trust tracking.
                               Too low → false tracks. Too high → too many failures.
            orb_search_margin: How far outside last bbox to search. 0.8 = 80% bbox size as margin.
                               Increase if brush moves fast between frames.
        """
        print("Loading TFLite model for Pi...")

        try:
            import tflite_runtime.interpreter as tflite
            self.interpreter = tflite.Interpreter(model_path=model_path)
            print("Using tflite-runtime")
        except ImportError:
            try:
                import tensorflow as tf
                self.interpreter = tf.lite.Interpreter(model_path=model_path)
                print("Using tensorflow")
            except ImportError:
                raise ImportError(
                    "Neither tflite-runtime nor tensorflow found!\n"
                    "Install with: pip install tflite-runtime"
                )

        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        print(f"✓ TFLite model loaded from {model_path}")

        self.img_size = img_size
        self.confidence_threshold = confidence_threshold
        self.detection_interval = detection_interval

        # ORB detector — nfeatures controls speed/robustness tradeoff
        self.orb = cv2.ORB_create(nfeatures=orb_n_features)

        # BFMatcher with Hamming distance (correct for ORB binary descriptors)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.orb_match_ratio = orb_match_ratio
        self.orb_min_matches = orb_min_matches
        self.orb_search_margin = orb_search_margin

        # Tracking state
        self.ref_keypoints = None       # Keypoints from last CNN detection (in ROI coords)
        self.ref_descriptors = None     # Descriptors from last CNN detection
        self.ref_bbox = None            # The bbox those keypoints came from
        self.last_bbox = None           # Most recent tracked bbox
        self.is_tracking = False
        self.frames_since_detection = 0

        # Stats
        self.stats = {
            'tflite_detections': 0,
            'orb_matches': 0,
            'failures': 0,
        }

        # Warm up model
        print("Warming up...")
        dummy = np.random.randn(*self.input_details[0]['shape']).astype(np.float32)
        self.interpreter.set_tensor(self.input_details[0]['index'], dummy)
        self.interpreter.invoke()
        print("✓ Ready")

    # ------------------------------------------------------------------
    # Public interface (unchanged from original)
    # ------------------------------------------------------------------

    def process_frame(self, frame):
        """
        Process one frame.

        Returns:
            bbox:       (x, y, w, h) in pixel coords, or None
            confidence: float [0, 1]
            method:     'tflite' | 'orb' | 'none'
        """
        self.frames_since_detection += 1

        need_detection = (
            not self.is_tracking
            or self.frames_since_detection >= self.detection_interval
        )

        if need_detection:
            bbox, confidence = self._detect_with_tflite(frame)

            if bbox and confidence >= self.confidence_threshold:
                self._initialize_orb(frame, bbox)
                self.stats['tflite_detections'] += 1
                return bbox, confidence, 'tflite'
            else:
                self.is_tracking = False
                self.stats['failures'] += 1
                return None, confidence if bbox else 0.0, 'none'
        else:
            bbox, confidence = self._track_with_orb(frame)

            if bbox and confidence >= 0.0:   # confidence here = match ratio
                self.last_bbox = bbox
                self.stats['orb_matches'] += 1
                return bbox, confidence, 'orb'
            else:
                # ORB lost it — force CNN on next frame
                self.is_tracking = False
                self.frames_since_detection = self.detection_interval
                self.stats['failures'] += 1
                return None, 0.0, 'none'

    def reset(self):
        self.ref_keypoints = None
        self.ref_descriptors = None
        self.ref_bbox = None
        self.last_bbox = None
        self.is_tracking = False
        self.frames_since_detection = 0

    def get_statistics(self):
        total = sum(self.stats.values())
        return {
            **self.stats,
            'total_frames': total,
            'tflite_percentage': (
                self.stats['tflite_detections'] / total * 100 if total > 0 else 0
            ),
        }

    # ------------------------------------------------------------------
    # TFLite inference (unchanged from original)
    # ------------------------------------------------------------------

    def _detect_with_tflite(self, frame):
        """Run TFLite inference on full frame."""
        h, w = frame.shape[:2]

        # Get model input shape dynamically
        input_shape = self.input_details[0]['shape']

        # Handle both NHWC and NCHW models
        if len(input_shape) == 4:
            if input_shape[1] == 3:  # NCHW (1,3,416,416)
                _, c, height, width = input_shape
                nchw = True
            else:  # NHWC (1,416,416,3)
                _, height, width, c = input_shape
                nchw = False
        else:
            raise ValueError("Unexpected input shape:", input_shape)

        # Resize to model input size
        resized = cv2.resize(frame, (width, height))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        input_tensor = rgb.astype(np.float32) / 255.0

        if nchw:
            input_tensor = np.transpose(input_tensor, (2, 0, 1))

        input_tensor = np.expand_dims(input_tensor, 0).astype(np.float32)

        self.interpreter.set_tensor(self.input_details[0]['index'], input_tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]['index'])

        pred = output[0]
        x_center, y_center, width, height, confidence = pred

        if confidence < self.confidence_threshold:
            return None, float(confidence)

        x_center_px = int(x_center * w)
        y_center_px = int(y_center * h)
        width_px    = int(width * w)
        height_px   = int(height * h)

        x = max(0, x_center_px - width_px // 2)
        y = max(0, y_center_px - height_px // 2)
        width_px  = min(width_px,  w - x)
        height_px = min(height_px, h - y)

        if width_px <= 0 or height_px <= 0:
            return None, float(confidence)

        return (x, y, width_px, height_px), float(confidence)

    # ------------------------------------------------------------------
    # ORB tracking
    # ------------------------------------------------------------------

    def _initialize_orb(self, frame, bbox):
        """
        Extract ORB keypoints from the detected brush region.

        We work on grayscale — ORB is intensity-based, color adds nothing.
        We add a small margin around the bbox so keypoints near the edge
        of the brush are also captured (they move with the brush and are
        often the most distinctive).
        """
        x, y, w, h = bbox
        if w <= 10 or h <= 10:
            return

        frame_h, frame_w = frame.shape[:2]

        # Add a small margin (20% of bbox) so we catch edge keypoints
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        rx1 = max(0, x - margin_x)
        ry1 = max(0, y - margin_y)
        rx2 = min(frame_w, x + w + margin_x)
        ry2 = min(frame_h, y + h + margin_y)

        roi = frame[ry1:ry2, rx1:rx2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        kp, desc = self.orb.detectAndCompute(gray_roi, None)

        if desc is None or len(kp) < self.orb_min_matches:
            # Not enough texture in the brush region to track with ORB.
            # This can happen on very smooth/plain brush handles.
            # Fall back to is_tracking=False so CNN will retry next frame.
            self.is_tracking = False
            return

        # Store keypoints in full-frame coordinates for easier debugging,
        # but we only need them relative to the ROI origin for matching.
        self.ref_keypoints  = kp
        self.ref_descriptors = desc
        self.ref_bbox       = (rx1, ry1, rx2 - rx1, ry2 - ry1)  # expanded bbox in frame coords
        self.last_bbox      = bbox                                 # tight CNN bbox
        self.is_tracking    = True
        self.frames_since_detection = 0

    def _track_with_orb(self, frame):
        """
        Match ORB descriptors from the reference frame to the current frame.

        Strategy:
        1. Crop a search region around last known bbox (larger than bbox to
           accommodate fast motion / direction change).
        2. Detect ORB keypoints in that search region.
        3. Match descriptors with ratio test (filters ambiguous matches).
        4. If enough good matches: estimate new bbox from keypoint displacement.
        5. Return new bbox and a confidence score (fraction of matched keypoints).

        Why search region and not full frame:
        - Limits false matches from other objects (hand, face, background)
        - Keeps compute cost low on Pi
        """
        if self.ref_descriptors is None or self.last_bbox is None:
            return None, 0.0

        frame_h, frame_w = frame.shape[:2]
        x, y, w, h = self.last_bbox

        # Search region: bbox + margin on all sides
        # Larger margin = handles faster motion but risks false matches
        margin_x = int(w * self.orb_search_margin)
        margin_y = int(h * self.orb_search_margin)
        sx1 = max(0, x - margin_x)
        sy1 = max(0, y - margin_y)
        sx2 = min(frame_w, x + w + margin_x)
        sy2 = min(frame_h, y + h + margin_y)

        search = frame[sy1:sy2, sx1:sx2]
        if search.size == 0:
            return None, 0.0

        gray_search = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        cur_kp, cur_desc = self.orb.detectAndCompute(gray_search, None)

        if cur_desc is None or len(cur_kp) < self.orb_min_matches:
            return None, 0.0

        # kNN match: k=2 so we can apply Lowe's ratio test
        try:
            matches = self.matcher.knnMatch(self.ref_descriptors, cur_desc, k=2)
        except cv2.error:
            return None, 0.0

        # Lowe's ratio test: keep match only if best match is clearly better
        # than second best. Eliminates ambiguous / background matches.
        good = []
        for m_pair in matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < self.orb_match_ratio * n.distance:
                    good.append(m)

        if len(good) < self.orb_min_matches:
            return None, 0.0

        # Estimate displacement from matched keypoint pairs
        # ref keypoints are in ROI-of-reference coords; we need to map them
        # to full-frame coords via ref_bbox origin, then to search region coords.
        ref_rx1, ref_ry1 = self.ref_bbox[0], self.ref_bbox[1]

        displacements = []
        for m in good:
            # Reference keypoint in full-frame coords
            ref_pt = self.ref_keypoints[m.queryIdx].pt
            ref_x_frame = ref_pt[0] + ref_rx1
            ref_y_frame = ref_pt[1] + ref_ry1

            # Current keypoint in full-frame coords
            cur_pt = cur_kp[m.trainIdx].pt
            cur_x_frame = cur_pt[0] + sx1
            cur_y_frame = cur_pt[1] + sy1

            displacements.append((
                cur_x_frame - ref_x_frame,
                cur_y_frame - ref_y_frame,
            ))

        if not displacements:
            return None, 0.0

        # Use median displacement to be robust against outlier matches
        # (e.g. a match that landed on the hand instead of the brush)
        dx = float(np.median([d[0] for d in displacements]))
        dy = float(np.median([d[1] for d in displacements]))

        # Apply displacement to last tight bbox
        new_x = int(x + dx)
        new_y = int(y + dy)

        # Clamp to frame bounds
        new_x = max(0, min(frame_w - w, new_x))
        new_y = max(0, min(frame_h - h, new_y))

        # Confidence = fraction of reference keypoints that found a good match
        confidence = len(good) / max(len(self.ref_keypoints), 1)

        return (new_x, new_y, w, h), float(confidence)
