"""
Sparse optical flow (Lucas-Kanade) tracker between CNN detections.

Key insight: the toothbrush itself is smooth/featureless, so we track
Shi-Tomasi corners in an EXPANDED region (2x bbox) that includes the
hand, fingers, and surrounding context. The median motion of these
trackable points moves the bbox.
"""
import cv2
import numpy as np


class OptFlowTracker:
    def __init__(self, max_corners=80, min_points=5, expand=2.0,
                 max_displacement_frac=0.25, fb_threshold=3.0):
        """
        max_corners:            max Shi-Tomasi corners to detect in expanded ROI
        min_points:             minimum tracked points to consider success
        expand:                 expand bbox by this factor for corner detection
        max_displacement_frac:  max per-frame displacement as fraction of bbox size
        fb_threshold:           forward-backward error threshold in pixels
        """
        self.max_corners = max_corners
        self.min_points = min_points
        self.expand = expand
        self.max_displacement_frac = max_displacement_frac
        self.fb_threshold = fb_threshold

        # Shi-Tomasi corner params
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=7,
        )

        # Lucas-Kanade params
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        self.prev_gray = None
        self.points = None       # Nx2 float32 array of tracked points
        self.last_bbox = None
        self._init_point_count = 0

    def _find_corners(self, gray, bbox):
        """Find Shi-Tomasi corners in an expanded region around bbox."""
        x, y, w, h = bbox
        H, W = gray.shape[:2]

        # Expand the ROI to capture hand/context features
        ew = int(w * self.expand)
        eh = int(h * self.expand)
        cx, cy = x + w // 2, y + h // 2
        x1 = max(0, cx - ew // 2)
        y1 = max(0, cy - eh // 2)
        x2 = min(W, cx + ew // 2)
        y2 = min(H, cy + eh // 2)

        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return np.empty((0, 2), dtype=np.float32)

        # Create mask that includes the whole expanded ROI
        corners = cv2.goodFeaturesToTrack(roi, mask=None, **self.feature_params)
        if corners is None or len(corners) == 0:
            return np.empty((0, 2), dtype=np.float32)

        # Convert from ROI coords to frame coords
        pts = corners.reshape(-1, 2)
        pts[:, 0] += x1
        pts[:, 1] += y1
        return pts.astype(np.float32)

    def init(self, frame, bbox):
        """Initialize tracker with CNN-detected bbox."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        self.prev_gray = gray
        self.last_bbox = tuple(int(v) for v in bbox)
        self.points = self._find_corners(gray, self.last_bbox)
        self._init_point_count = max(len(self.points), 1)

    def update(self, frame):
        """
        Track points to new frame. Returns (bbox, confidence) or (None, 0.0).
        """
        if self.prev_gray is None or self.points is None or len(self.points) < self.min_points:
            return None, 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        # Track points forward
        pts_old = self.points.reshape(-1, 1, 2)
        pts_new, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, pts_old, None, **self.lk_params
        )

        if pts_new is None:
            self.prev_gray = gray
            return None, 0.0

        status = status.ravel()
        good_mask = status == 1

        # Forward-backward consistency check
        if good_mask.sum() >= self.min_points:
            pts_back, status_back, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, pts_new, None, **self.lk_params
            )
            if pts_back is not None:
                status_back = status_back.ravel()
                fb_err = np.linalg.norm(
                    pts_old.reshape(-1, 2) - pts_back.reshape(-1, 2), axis=1
                )
                good_mask = good_mask & (status_back == 1) & (fb_err < self.fb_threshold)

        good_old = pts_old.reshape(-1, 2)[good_mask]
        good_new = pts_new.reshape(-1, 2)[good_mask]

        if len(good_new) < self.min_points:
            self.prev_gray = gray
            return None, 0.0

        # Median displacement (robust to outliers)
        displacements = good_new - good_old
        dx = np.median(displacements[:, 0])
        dy = np.median(displacements[:, 1])

        # Cap displacement per frame
        x, y, w, h = self.last_bbox
        max_move = max(w, h) * self.max_displacement_frac
        dx = np.clip(dx, -max_move, max_move)
        dy = np.clip(dy, -max_move, max_move)

        # Update bbox
        H, W = gray.shape[:2]
        new_x = int(np.clip(x + dx, 0, W - w))
        new_y = int(np.clip(y + dy, 0, H - h))
        self.last_bbox = (new_x, new_y, w, h)

        # Update tracked points
        self.points = good_new
        self.prev_gray = gray

        # Confidence: ratio of surviving points
        conf = min(1.0, len(good_new) / self._init_point_count)
        return self.last_bbox, conf

    def reset(self):
        self.prev_gray = None
        self.points = None
        self.last_bbox = None
        self._init_point_count = 0
