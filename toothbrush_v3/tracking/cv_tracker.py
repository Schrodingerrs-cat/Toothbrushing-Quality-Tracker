"""
OpenCV built-in tracker wrappers (MOSSE, KCF) as alternatives to ORB.
Both are extremely fast and suitable for RPi.
"""
import cv2


class CVTracker:
    """
    Wrapper around OpenCV's MOSSE or KCF tracker.
    Provides the same init/update interface as ORBTracker.
    """

    def __init__(self, tracker_type="mosse"):
        self.tracker_type = tracker_type.lower()
        self._tracker = None
        self.last_bbox = None

    def _create_tracker(self):
        if self.tracker_type == "mosse":
            # MOSSE: extremely fast (hundreds of FPS), good for real-time
            try:
                return cv2.legacy.TrackerMOSSE_create()
            except AttributeError:
                return cv2.TrackerMOSSE_create()
        elif self.tracker_type == "kcf":
            # KCF: slightly slower but more robust than MOSSE
            try:
                return cv2.TrackerKCF_create()
            except AttributeError:
                return cv2.legacy.TrackerKCF_create()
        else:
            raise ValueError(f"Unknown tracker type: {self.tracker_type}. Use 'mosse' or 'kcf'.")

    def init(self, frame, bbox):
        """
        Initialize tracker.
        bbox: (x, y, w, h) in pixel coordinates.
        """
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            return False
        self._tracker = self._create_tracker()
        try:
            ok = self._tracker.init(frame, (x, y, w, h))
            if ok:
                self.last_bbox = bbox
            return ok
        except Exception:
            self._tracker = None
            return False

    def update(self, frame):
        """
        Returns (bbox, confidence) or (None, 0.0).
        OpenCV trackers return a boolean success flag rather than a continuous
        confidence score. We map success to 0.7 and failure to 0.0.
        """
        if self._tracker is None:
            return None, 0.0
        try:
            ok, box = self._tracker.update(frame)
        except Exception:
            return None, 0.0
        if ok and box is not None:
            x, y, w, h = [int(v) for v in box]
            if w > 0 and h > 0:
                self.last_bbox = (x, y, w, h)
                return self.last_bbox, 0.7
        return None, 0.0

    def reset(self):
        self._tracker = None
        self.last_bbox = None
