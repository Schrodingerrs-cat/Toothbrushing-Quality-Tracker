"""
CNN tracker optimized for Raspberry Pi.
Uses TorchScript model with aggressive optimizations.
"""

import cv2
import numpy as np
import torch
from pathlib import Path


class PiCNNTracker:
    def __init__(
        self,
        model_path,
        confidence_threshold=0.85,
        detection_interval=60,
        img_size=416,
    ):
        """
        Raspberry Pi CNN tracker using regular PyTorch model.
        """
        print("Loading CNN model for Pi...")

        # Import here to avoid issues
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent))
        from models.brush_detector import ToothbrushDetector

        # Load regular checkpoint
        self.model = ToothbrushDetector(pretrained=False, img_size=img_size)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.model.cpu()

        # Disable gradients
        for param in self.model.parameters():
            param.requires_grad = False

        print("✓ Model loaded (CPU mode)")

        self.img_size = img_size
        self.confidence_threshold = confidence_threshold
        self.detection_interval = detection_interval

        # State
        self.template = None
        self.last_bbox = None
        self.is_tracking = False
        self.frames_since_detection = 0

        # Template matching threshold
        self.template_threshold = 0.6

        # Stats
        self.stats = {
            'cnn_detections': 0,
            'template_matches': 0,
            'failures': 0,
        }

        # Warm up model
        print("Warming up model...")
        dummy_input = torch.randn(1, 3, img_size, img_size)
        with torch.no_grad():
            _ = self.model(dummy_input)
        print("✓ Model ready")

    def process_frame(self, frame):
        """
        Process frame with CNN + template tracking.

        Returns:
            bbox: (x, y, w, h) or None
            confidence: float
            method: 'cnn', 'template', or 'none'
        """
        self.frames_since_detection += 1

        # Decide: run CNN or template?
        need_cnn = (
            not self.is_tracking or
            self.frames_since_detection >= self.detection_interval
        )

        if need_cnn:
            # Run CNN (slow)
            bbox, confidence = self._detect_with_cnn(frame)

            if bbox is not None and confidence >= self.confidence_threshold:
                self._initialize_template(frame, bbox)
                self.stats['cnn_detections'] += 1
                return bbox, confidence, 'cnn'
            else:
                self.is_tracking = False
                self.stats['failures'] += 1
                return None, confidence if bbox else 0.0, 'none'

        else:
            # Use template (fast)
            bbox, confidence = self._track_with_template(frame)

            if bbox is not None and confidence >= self.template_threshold:
                self.last_bbox = bbox
                self.stats['template_matches'] += 1
                return bbox, confidence, 'template'
            else:
                # Force CNN next frame
                self.is_tracking = False
                self.frames_since_detection = self.detection_interval
                self.stats['failures'] += 1
                return None, 0.0, 'none'

    def _detect_with_cnn(self, frame):
        """Run CNN detection (SLOW on Pi)"""
        h, w = frame.shape[:2]

        # Resize to model input size
        resized = cv2.resize(frame, (self.img_size, self.img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize
        normalized = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (normalized - mean) / std

        # To tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)

        # Inference
        with torch.no_grad():
            prediction = self.model(tensor)

        # Parse output
        pred = prediction[0].cpu().numpy()
        x_center, y_center, width, height, confidence = pred

        if confidence < self.confidence_threshold:
            return None, float(confidence)

        # Convert to pixel coordinates
        x_center_px = int(x_center * w)
        y_center_px = int(y_center * h)
        width_px = int(width * w)
        height_px = int(height * h)

        x = max(0, x_center_px - width_px // 2)
        y = max(0, y_center_px - height_px // 2)
        width_px = min(width_px, w - x)
        height_px = min(height_px, h - y)

        if width_px <= 0 or height_px <= 0:
            return None, float(confidence)

        return (x, y, width_px, height_px), float(confidence)

    def _track_with_template(self, frame):
        """Template matching (FAST)"""
        if self.template is None or self.last_bbox is None:
            return None, 0.0

        x, y, w, h = self.last_bbox

        # Search region
        margin = max(w, h) // 2
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)

        search_region = frame[y1:y2, x1:x2]

        if search_region.size == 0:
            return None, 0.0

        # Match template
        result = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < self.template_threshold:
            return None, float(max_val)

        match_x = x1 + max_loc[0]
        match_y = y1 + max_loc[1]

        return (match_x, match_y, w, h), float(max_val)

    def _initialize_template(self, frame, bbox):
        """Extract template"""
        x, y, w, h = bbox

        if w > 10 and h > 10:
            self.template = frame[y:y+h, x:x+w].copy()
            self.last_bbox = bbox
            self.is_tracking = True
            self.frames_since_detection = 0

    def reset(self):
        """Reset tracker"""
        self.template = None
        self.last_bbox = None
        self.is_tracking = False
        self.frames_since_detection = 0

    def get_statistics(self):
        """Get stats"""
        total = sum(self.stats.values())
        return {
            **self.stats,
            'total_frames': total,
            'cnn_percentage': self.stats['cnn_detections'] / total * 100 if total > 0 else 0,
            'template_percentage': self.stats['template_matches'] / total * 100 if total > 0 else 0,
        }
