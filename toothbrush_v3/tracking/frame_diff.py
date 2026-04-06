"""
Motion mask + ROI hint from frame differencing. Layer 3; runs only on tracking failure.
"""
import cv2
import numpy as np


class FrameDiffROI:
    def __init__(self, diff_thresh=25, min_area=500, margin_ratio=0.5):
        self.diff_thresh = diff_thresh
        self.min_area = min_area
        self.margin_ratio = margin_ratio
        self.prev_gray = None
        self.last_bbox = None

    def set_last_bbox(self, bbox):
        self.last_bbox = bbox

    def update(self, frame):
        """
        Returns ROI hint (x, y, w, h) or None. Caller should force CNN on next frame with this ROI.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.prev_gray is None:
            self.prev_gray = gray
            return None
        diff = cv2.absdiff(self.prev_gray, gray)
        _, mask = cv2.threshold(diff, self.diff_thresh, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.prev_gray = gray
        if not contours or self.last_bbox is None:
            return None
        x, y, w, h = self.last_bbox
        cx, cy = x + w // 2, y + h // 2
        margin = int(max(w, h) * (1 + self.margin_ratio))
        best = None
        best_area = 0
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            mx, my, mw, mh = cv2.boundingRect(c)
            mc = mx + mw // 2, my + mh // 2
            if abs(mc[0] - cx) < margin and abs(mc[1] - cy) < margin:
                if cv2.contourArea(c) > best_area:
                    best_area = cv2.contourArea(c)
                    best = (mx, my, mw, mh)
        return best
