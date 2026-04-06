"""
Hybrid toothbrush tracker combining:
- CNN detection (initial + re-detection)
- Template matching (primary tracking)
- Spatial consistency validation
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.brush_detector import ToothbrushDetector


class HybridBrushTracker:
    def __init__(
        self,
        model_path,
        device='cuda',
        detection_interval=30,  # Re-detect every N frames
        template_match_threshold=0.6,
        cnn_confidence_threshold=0.7,
        img_size=416,
    ):
        """
        Hybrid tracker that combines CNN detection with template matching.

        Args:
            model_path: Path to trained CNN model
            device: 'cuda' or 'cpu'
            detection_interval: How often to run CNN (frames)
            template_match_threshold: Minimum template match score
            cnn_confidence_threshold: Minimum CNN detection confidence
        """
        # Load CNN model
        self.device = device
        self.img_size = img_size
        self.model = ToothbrushDetector(pretrained=False, img_size=img_size)

        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()

        print(f"✓ Loaded CNN model from {model_path}")

        # Tracking state
        self.is_tracking = False
        self.template = None
        self.last_bbox = None  # (x, y, w, h) in pixel coordinates
        self.frames_since_detection = 0
        self.detection_interval = detection_interval

        # Thresholds
        self.template_threshold = template_match_threshold
        self.cnn_threshold = cnn_confidence_threshold

        # Statistics
        self.stats = {
            'cnn_detections': 0,
            'template_matches': 0,
            'tracking_losses': 0,
        }

    def process_frame(self, frame):
        """
        Process a single frame.

        Returns:
            bbox: (x, y, w, h) in pixel coordinates, or None
            confidence: detection confidence
            method: 'cnn', 'template', or 'none'
        """
        self.frames_since_detection += 1

        # Decide: CNN detection or template tracking?
        if not self.is_tracking or self.frames_since_detection >= self.detection_interval:
            # Run CNN detection
            bbox, confidence, method = self._detect_with_cnn(frame)

            if bbox is not None:
                self._update_tracker(frame, bbox)
                self.stats['cnn_detections'] += 1
                return bbox, confidence, 'cnn'
            else:
                # Lost tracking
                self.is_tracking = False
                self.template = None
                self.stats['tracking_losses'] += 1
                return None, 0.0, 'none'

        else:
            # Try template matching first (fast)
            bbox, confidence = self._track_with_template(frame)

            if confidence >= self.template_threshold:
                # Template tracking successful
                self.last_bbox = bbox
                self.stats['template_matches'] += 1
                return bbox, confidence, 'template'
            else:
                # Template failed - fall back to CNN
                bbox, confidence, method = self._detect_with_cnn(frame)

                if bbox is not None:
                    self._update_tracker(frame, bbox)
                    self.stats['cnn_detections'] += 1
                    return bbox, confidence, 'cnn'
                else:
                    self.is_tracking = False
                    self.stats['tracking_losses'] += 1
                    return None, 0.0, 'none'

    def _detect_with_cnn(self, frame):
        """Run CNN detection on frame"""
        # Preprocess
        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (self.img_size, self.img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize
        normalized = rgb.astype(np.float32) / 255.0  # ← Already float32
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ← Add dtype
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)    # ← Add dtype
        normalized = (normalized - mean) / std

        # To tensor (float32, not float64/double)
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).float()  # ← Add .float()
        tensor = tensor.to(self.device)

        # Inference
        with torch.no_grad():
            prediction = self.model(tensor)

        # Parse output: [x_center, y_center, width, height, confidence]
        pred = prediction[0].cpu().numpy()
        x_center, y_center, width, height, confidence = pred

        if confidence < self.cnn_threshold:
            return None, 0.0, 'none'

        # Convert from normalized to pixel coordinates
        x_center_px = int(x_center * w)
        y_center_px = int(y_center * h)
        width_px = int(width * w)
        height_px = int(height * h)

        x = x_center_px - width_px // 2
        y = y_center_px - height_px // 2

        # Clamp to frame bounds
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        width_px = min(width_px, w - x)
        height_px = min(height_px, h - y)

        bbox = (x, y, width_px, height_px)

        return bbox, float(confidence), 'cnn'

    def _track_with_template(self, frame):
        """Track using template matching"""
        if self.template is None or self.last_bbox is None:
            return None, 0.0

        x, y, w, h = self.last_bbox

        # Define search region (1.5x the bbox size)
        search_margin = int(max(w, h) * 0.5)
        x1 = max(0, x - search_margin)
        y1 = max(0, y - search_margin)
        x2 = min(frame.shape[1], x + w + search_margin)
        y2 = min(frame.shape[0], y + h + search_margin)

        search_region = frame[y1:y2, x1:x2]

        if search_region.size == 0:
            return None, 0.0

        # Template matching
        result = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < self.template_threshold:
            return None, float(max_val)

        # Convert match location to frame coordinates
        match_x = x1 + max_loc[0]
        match_y = y1 + max_loc[1]

        bbox = (match_x, match_y, w, h)

        return bbox, float(max_val)

    def _update_tracker(self, frame, bbox):
        """Update tracker with new detection"""
        x, y, w, h = bbox

        # Validate bbox is within frame
        if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
            x = max(0, x)
            y = max(0, y)
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)

        # Extract template
        if w > 10 and h > 10:  # Sanity check
            self.template = frame[y:y+h, x:x+w].copy()
            self.last_bbox = (x, y, w, h)
            self.is_tracking = True
            self.frames_since_detection = 0

    def reset(self):
        """Reset tracker state"""
        self.is_tracking = False
        self.template = None
        self.last_bbox = None
        self.frames_since_detection = 0

    def get_statistics(self):
        """Get tracking statistics"""
        total = sum(self.stats.values())
        return {
            **self.stats,
            'total_frames': total,
            'cnn_percentage': self.stats['cnn_detections'] / total * 100 if total > 0 else 0,
            'template_percentage': self.stats['template_matches'] / total * 100 if total > 0 else 0,
        }
