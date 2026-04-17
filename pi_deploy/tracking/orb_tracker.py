"""
ORB feature tracking between CNN detections. Layer 2 in pipeline.
Uses a padded ROI for init so small or low-texture detections still get enough features.
"""
import cv2
import numpy as np


class ORBTracker:
    def __init__(self, n_features=300, match_ratio=0.75, min_matches=6, search_margin=1.2):
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.match_ratio = match_ratio
        self.min_matches = min_matches
        self.search_margin = search_margin
        self.ref_kp = None
        self.ref_desc = None
        self.ref_bbox = None
        self.last_bbox = None
        self._ref_roi_xy = (0, 0)  # (x1,y1) of the ROI used for ref_kp (frame coords)
        self._min_roi_size = 40

    def init(self, frame, bbox):
        x, y, w, h = bbox
        H, W = frame.shape[:2]
        # Use a much larger ROI (3x bbox size, min 120px) so ORB captures
        # surrounding context (hand, face) — the toothbrush itself is too
        # smooth/featureless for reliable keypoints.
        size = max(w * 3, h * 3, self._min_roi_size * 3, 120)
        cx, cy = x + w // 2, y + h // 2
        x1 = max(0, min(cx - size // 2, W - size))
        y1 = max(0, min(cy - size // 2, H - size))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x1 + size), min(H, y1 + size)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        self.ref_kp, self.ref_desc = self.orb.detectAndCompute(gray, None)
        self.ref_bbox = bbox
        self.last_bbox = bbox
        self._ref_roi_xy = (x1, y1)

    def update(self, frame):
        """
        Returns (bbox, confidence) or (None, 0.0).
        """
        if self.ref_desc is None or self.last_bbox is None or len(self.ref_kp) < self.min_matches:
            return None, 0.0
        x, y, w, h = self.last_bbox
        margin = int(max(w, h) * self.search_margin)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)
        search = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        kp, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kp) < self.min_matches:
            return None, 0.0
        matches = self.matcher.knnMatch(self.ref_desc, desc, k=2)
        good = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < self.match_ratio * n.distance:
                    good.append(m)
        if len(good) < self.min_matches:
            return None, 0.0
        src_pts = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good])
        rx, ry = self._ref_roi_xy
        src_pts[:, 0] += rx
        src_pts[:, 1] += ry
        dst_pts[:, 0] += x1
        dst_pts[:, 1] += y1
        dx = np.median(dst_pts[:, 0] - src_pts[:, 0])
        dy = np.median(dst_pts[:, 1] - src_pts[:, 1])
        # Cap displacement per frame to reduce drift when hand is stable (max 15% of bbox size)
        max_move = max(2, int(max(w, h) * 0.15))
        dx = np.clip(dx, -max_move, max_move)
        dy = np.clip(dy, -max_move, max_move)
        new_x = int(x + dx)
        new_y = int(y + dy)
        new_x = max(0, min(frame.shape[1] - w, new_x))
        new_y = max(0, min(frame.shape[0] - h, new_y))
        conf = min(1.0, len(good) / 12.0)
        self.last_bbox = (new_x, new_y, w, h)
        return self.last_bbox, conf
