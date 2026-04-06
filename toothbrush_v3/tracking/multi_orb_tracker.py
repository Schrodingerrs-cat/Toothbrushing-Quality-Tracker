import cv2
import numpy as np
from collections import deque


class MultiReferenceORBTracker:
    """
    ORB tracker that maintains features from MULTIPLE CNN detections
    to make tracking more robust against jitter and occlusions.
    """

    def __init__(self, num_references: int = 3, nfeatures: int = 300):
        self.orb = cv2.ORB_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        # Store features from multiple reference frames
        self.reference_features = deque(maxlen=num_references)
        self.last_bbox = None

    def clear(self):
        self.reference_features.clear()
        self.last_bbox = None

    def add_reference(self, frame, bbox):
        """
        Add a new reference from a CNN detection.
        bbox: (x, y, w, h) in frame coordinates.
        """
        x, y, w, h = bbox
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        if w <= 0 or h <= 0:
            return False

        region = frame[y : y + h, x : x + w]
        gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        kp, desc = self.orb.detectAndCompute(gray_region, None)
        if desc is None or len(kp) < 5:
            return False

        # Translate keypoints into full-frame coordinates
        kp_frame = [
            cv2.KeyPoint(k.pt[0] + x, k.pt[1] + y, k.size, k.angle)
            for k in kp
        ]

        self.reference_features.append(
            {"keypoints": kp_frame, "descriptors": desc, "bbox": bbox}
        )
        self.last_bbox = bbox
        return True

    def update(self, frame):
        """
        Track using all stored reference features.
        Returns (bbox, confidence) or (None, 0.0).
        """
        if not self.reference_features or self.last_bbox is None:
            return None, 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Search region: expand last bbox slightly
        x, y, w, h = self.last_bbox
        margin_x = int(w * 0.25)
        margin_y = int(h * 0.25)
        search_x = max(0, x - margin_x)
        search_y = max(0, y - margin_y)
        search_w = min(frame.shape[1] - search_x, w + 2 * margin_x)
        search_h = min(frame.shape[0] - search_y, h + 2 * margin_y)
        if search_w <= 0 or search_h <= 0:
            return None, 0.0

        search_region = gray[search_y : search_y + search_h, search_x : search_x + search_w]
        kp_curr, desc_curr = self.orb.detectAndCompute(search_region, None)
        if desc_curr is None or len(kp_curr) < 5:
            return None, 0.0

        kp_curr = [
            cv2.KeyPoint(k.pt[0] + search_x, k.pt[1] + search_y, k.size, k.angle)
            for k in kp_curr
        ]

        all_src_pts = []
        all_dst_pts = []

        for ref in self.reference_features:
            matches = self.matcher.knnMatch(ref["descriptors"], desc_curr, k=2)
            good = []
            for m_n in matches:
                if len(m_n) == 2:
                    m, n = m_n
                    if m.distance < 0.75 * n.distance:
                        good.append(m)
            if len(good) >= 3:
                src_pts = np.float32(
                    [ref["keypoints"][m.queryIdx].pt for m in good]
                )
                dst_pts = np.float32(
                    [kp_curr[m.trainIdx].pt for m in good]
                )
                all_src_pts.append(src_pts)
                all_dst_pts.append(dst_pts)

        if not all_src_pts:
            return None, 0.0

        all_src = np.vstack(all_src_pts)
        all_dst = np.vstack(all_dst_pts)
        if len(all_src) < 8:
            return None, 0.0

        M, mask = cv2.estimateAffinePartial2D(
            all_src, all_dst, method=cv2.RANSAC, ransacReprojThreshold=5.0
        )

        if M is None:
            # Fallback: median displacement
            disp = all_dst - all_src
            dx = float(np.median(disp[:, 0]))
            dy = float(np.median(disp[:, 1]))
            x, y, w, h = self.last_bbox
            new_x = int(x + dx)
            new_y = int(y + dy)
        else:
            # Transform bbox corners
            x, y, w, h = self.last_bbox
            corners = np.float32(
                [
                    [x, y],
                    [x + w, y],
                    [x + w, y + h],
                    [x, y + h],
                ]
            ).reshape(-1, 1, 2)
            transformed = cv2.transform(corners, M)
            xs = transformed[:, 0, 0]
            ys = transformed[:, 0, 1]
            new_x = int(np.min(xs))
            new_y = int(np.min(ys))
            w = int(np.max(xs) - new_x)
            h = int(np.max(ys) - new_y)

        # Clamp to frame
        new_x = max(0, min(new_x, frame.shape[1] - w))
        new_y = max(0, min(new_y, frame.shape[0] - h))
        new_bbox = (new_x, new_y, w, h)
        self.last_bbox = new_bbox

        if M is not None and mask is not None:
            num_inliers = int(np.sum(mask))
            confidence = min(1.0, num_inliers / 15.0)
        else:
            confidence = min(1.0, len(all_src) / 20.0)

        return new_bbox, float(confidence)

