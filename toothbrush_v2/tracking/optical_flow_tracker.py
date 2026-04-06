import cv2
import numpy as np


class OpticalFlowTracker:
    """
    Lucas-Kanade optical flow tracker for a toothbrush bbox.
    Uses a small grid of points inside the bbox and tracks their motion
    between frames to update the bbox position.
    """

    def __init__(self, flow_scale: float = 0.5):
        # Previous grayscale frame at reduced resolution
        self.prev_gray = None
        # Last known bbox in full-resolution frame coordinates
        self.last_bbox = None
        # Scaling factor used for the flow image (0 < flow_scale <= 1)
        self.flow_scale = flow_scale

        # Lucas-Kanade parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                10,
                0.03,
            ),
        )

        # Points to track in flow image coordinates
        self.track_points = None

    def init(self, frame, bbox):
        """
        Initialize tracking from a CNN detection.
        bbox: (x, y, w, h) in full-resolution frame coordinates.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        small_h, small_w = int(h * self.flow_scale), int(w * self.flow_scale)
        if small_w <= 0 or small_h <= 0:
            return

        self.prev_gray = cv2.resize(gray, (small_w, small_h))

        x, y, bw, bh = bbox
        # Scale bbox to flow image coordinates
        x_s = int(x * self.flow_scale)
        y_s = int(y * self.flow_scale)
        w_s = int(bw * self.flow_scale)
        h_s = int(bh * self.flow_scale)

        if w_s <= 10 or h_s <= 10:
            # Very small region; still create a minimal grid
            w_s = max(w_s, 10)
            h_s = max(h_s, 10)

        # 5x5 grid inside the scaled bbox
        grid_x = np.linspace(x_s + 5, x_s + w_s - 5, 5)
        grid_y = np.linspace(y_s + 5, y_s + h_s - 5, 5)

        points = []
        for gx in grid_x:
            for gy in grid_y:
                points.append([gx, gy])

        self.track_points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
        self.last_bbox = bbox

    def update(self, frame):
        """
        Track using optical flow.
        Returns (bbox, confidence) or (None, 0.0).
        """
        if self.prev_gray is None or self.track_points is None or self.last_bbox is None:
            return None, 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        small_h, small_w = int(h * self.flow_scale), int(w * self.flow_scale)
        if small_w <= 0 or small_h <= 0:
            return None, 0.0

        curr_gray = cv2.resize(gray, (small_w, small_h))

        new_points, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            curr_gray,
            self.track_points,
            None,
            **self.lk_params,
        )

        if new_points is None or status is None:
            return None, 0.0

        status = status.reshape(-1)
        good_new = new_points[status == 1]
        good_old = self.track_points[status == 1]

        if len(good_new) < 5:
            return None, 0.0

        # Median displacement in flow-image coordinates
        displacement = good_new - good_old
        # Ensure shape (N, 2) even if coming from (N,1,2)
        displacement = displacement.reshape(-1, 2)
        median_dx = float(np.median(displacement[:, 0]))
        median_dy = float(np.median(displacement[:, 1]))

        x, y, bw, bh = self.last_bbox

        # Scale displacement back to full resolution
        dx = median_dx / self.flow_scale
        dy = median_dy / self.flow_scale

        new_x = int(x + dx)
        new_y = int(y + dy)

        new_x = max(0, min(new_x, frame.shape[1] - bw))
        new_y = max(0, min(new_y, frame.shape[0] - bh))

        new_bbox = (new_x, new_y, bw, bh)

        # Confidence: fraction of points successfully tracked
        confidence = float(len(good_new) / len(self.track_points))

        # Update internal state
        self.prev_gray = curr_gray
        self.track_points = good_new.reshape(-1, 1, 2)
        self.last_bbox = new_bbox

        return new_bbox, confidence

