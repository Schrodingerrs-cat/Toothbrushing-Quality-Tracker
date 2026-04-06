"""
Three-layer stack: CNN -> ORB -> frame_diff. Single process_frame().
CNN runs periodically or on re-init; ORB tracks between; frame_diff suggests ROI on failure.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
from tracking.detector import CNNDetector
from tracking.orb_tracker import ORBTracker
from tracking.frame_diff import FrameDiffROI


class TrackingPipeline:
    def __init__(
        self,
        model_path,
        img_size=224,
        confidence_threshold=0.85,
        detection_interval=60,
    ):
        self.detector = CNNDetector(model_path, img_size=img_size)
        self.orb = ORBTracker()
        self.frame_diff = FrameDiffROI()
        self.conf_threshold = confidence_threshold
        self.detection_interval = detection_interval
        self.img_size = img_size
        self.is_tracking = False
        self.frames_since_detection = 0
        self.last_bbox = None
        self._force_cnn_roi = None
        self._orb_updates_since_cnn = 0  # for soft re-init to reduce drift
        self.stats = {"cnn": 0, "orb": 0, "frame_diff": 0, "failures": 0}

    def _detect_fullframe_multiscale(self, frame):
        """Run detector at 1x and 0.5x; return best by confidence. Helps when brush is close (large) or far (small)."""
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
        Returns (bbox, confidence, method). method in ('cnn','orb','frame_diff','none').
        """
        self.frames_since_detection += 1
        need_cnn = (
            not self.is_tracking
            or self.frames_since_detection >= self.detection_interval
            or self._force_cnn_roi is not None
        )
        if need_cnn:
            roi = self._force_cnn_roi
            self._force_cnn_roi = None
            # Multi-scale when no ROI: run at 1x and 0.5x so brush detected both close and far
            if roi is None:
                bbox, conf = self._detect_fullframe_multiscale(frame)
            else:
                bbox, conf = self.detector.detect(frame, roi=roi)
            if bbox and conf >= self.conf_threshold:
                self.orb.init(frame, bbox)
                self.frame_diff.set_last_bbox(bbox)
                self.last_bbox = bbox
                self.is_tracking = True
                self.frames_since_detection = 0
                self._orb_updates_since_cnn = 0
                self.stats["cnn"] += 1
                return bbox, conf, "cnn"
            else:
                self.is_tracking = False
                self.stats["failures"] += 1
                # Layer 3: frame diff (motion) to suggest ROI for next CNN run
                roi_hint = self.frame_diff.update(frame)
                if roi_hint is not None:
                    self._force_cnn_roi = roi_hint
                    self.stats["frame_diff"] += 1
                    return None, conf if bbox else 0.0, "frame_diff"
                return None, conf if bbox else 0.0, "none"
        # Layer 2: ORB (no NN this frame)
        # Soft re-init every ~15 ORB updates so reference stays current and doesn't drift
        if self._orb_updates_since_cnn >= 15 and self.last_bbox is not None:
            self.orb.init(frame, self.last_bbox)
            self._orb_updates_since_cnn = 0
        bbox, conf = self.orb.update(frame)
        if bbox and conf >= 0.4:
            self.frame_diff.set_last_bbox(bbox)
            self.last_bbox = bbox
            self._orb_updates_since_cnn += 1
            self.stats["orb"] += 1
            return bbox, conf, "orb"
        self.is_tracking = False
        self.frames_since_detection = self.detection_interval
        self.stats["failures"] += 1
        roi_hint = self.frame_diff.update(frame)
        if roi_hint is not None:
            self._force_cnn_roi = roi_hint
            self.stats["frame_diff"] += 1
            return None, 0.0, "frame_diff"
        return None, 0.0, "none"

    def reset(self):
        self.orb.ref_kp = None
        self.orb.ref_desc = None
        self.orb.ref_bbox = None
        self.orb.last_bbox = None
        self.frame_diff.prev_gray = None
        self.frame_diff.last_bbox = None
        self.is_tracking = False
        self.frames_since_detection = 0
        self.last_bbox = None
        self._force_cnn_roi = None
        self._orb_updates_since_cnn = 0