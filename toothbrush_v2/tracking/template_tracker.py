import cv2
import numpy as np


class TemplateTracker:
    """
    v1-style template matching tracker.

    - init(frame, bbox): extracts a template patch from bbox.
    - update(frame): runs matchTemplate in a search region around last_bbox and returns new bbox + score.

    Notes:
    - Not scale-invariant: if brush size changes a lot, template matching will degrade.
    - Uses grayscale template/region for speed and robustness.
    """

    def __init__(self, template_threshold: float = 0.6, search_margin: float = 0.5):
        self.template_threshold = template_threshold
        # search margin is relative to max(w,h): 0.5 means expand by 50% each side
        self.search_margin = search_margin
        self.template = None
        self.last_bbox = None

    def init(self, frame, bbox):
        x, y, w, h = bbox
        if w <= 10 or h <= 10:
            return False
        patch = frame[y : y + h, x : x + w]
        if patch.size == 0:
            return False
        self.template = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        self.last_bbox = bbox
        return True

    def update(self, frame):
        """
        Returns (bbox, score) or (None, score).
        """
        if self.template is None or self.last_bbox is None:
            return None, 0.0

        x, y, w, h = self.last_bbox
        margin = int(max(w, h) * self.search_margin)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)

        search = frame[y1:y2, x1:x2]
        if search.size == 0:
            return None, 0.0

        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        # If template bigger than search region, cannot match
        th, tw = self.template.shape[:2]
        sh, sw = gray.shape[:2]
        if th > sh or tw > sw:
            return None, 0.0

        res = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val < self.template_threshold:
            return None, float(max_val)

        match_x = x1 + int(max_loc[0])
        match_y = y1 + int(max_loc[1])
        new_bbox = (match_x, match_y, w, h)
        self.last_bbox = new_bbox
        return new_bbox, float(max_val)

    def reset(self):
        self.template = None
        self.last_bbox = None
