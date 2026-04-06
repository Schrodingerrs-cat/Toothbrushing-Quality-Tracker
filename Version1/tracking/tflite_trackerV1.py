"""
TensorFlow Lite tracker for Raspberry Pi.
Optimized for ARM, faster than ONNX.
"""

import cv2
import numpy as np


class TFLiteBrushTracker:
    def __init__(
        self,
        model_path,
        confidence_threshold=0.85,
        detection_interval=60,
        img_size=416,
    ):
        """
        TFLite-based tracker for Pi.
        Supports both tensorflow and tflite-runtime.
        """
        print("Loading TFLite model for Pi...")

        # Try tflite-runtime first (lightweight, better for Pi)
        try:
            import tflite_runtime.interpreter as tflite
            self.interpreter = tflite.Interpreter(model_path=model_path)
            print("Using tflite-runtime")
        except ImportError:
            # Fall back to full TensorFlow
            try:
                import tensorflow as tf
                self.interpreter = tf.lite.Interpreter(model_path=model_path)
                print("Using tensorflow")
            except ImportError:
                raise ImportError(
                    "Neither tflite-runtime nor tensorflow found!\n"
                    "Install with: pip install tflite-runtime"
                )

        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        print(f"✓ TFLite model loaded from {model_path}")

        self.img_size = img_size
        self.confidence_threshold = confidence_threshold
        self.detection_interval = detection_interval

        # State
        self.template = None
        self.last_bbox = None
        self.is_tracking = False
        self.frames_since_detection = 0
        self.template_threshold = 0.6

        # Stats
        self.stats = {
            'tflite_detections': 0,
            'template_matches': 0,
            'failures': 0,
        }

        # Warm up
        print("Warming up...")
        dummy = np.random.randn(*self.input_details[0]['shape']).astype(np.float32)
        self.interpreter.set_tensor(self.input_details[0]['index'], dummy)
        self.interpreter.invoke()
        print("✓ Ready")

    def process_frame(self, frame):
        """Process frame with TFLite + template tracking"""
        self.frames_since_detection += 1

        need_detection = (
            not self.is_tracking or
            self.frames_since_detection >= self.detection_interval
        )

        if need_detection:
            bbox, confidence = self._detect_with_tflite(frame)

            if bbox and confidence >= self.confidence_threshold:
                self._initialize_template(frame, bbox)
                self.stats['tflite_detections'] += 1
                return bbox, confidence, 'tflite'
            else:
                self.is_tracking = False
                self.stats['failures'] += 1
                return None, confidence if bbox else 0.0, 'none'
        else:
            bbox, confidence = self._track_with_template(frame)

            if bbox and confidence >= self.template_threshold:
                self.last_bbox = bbox
                self.stats['template_matches'] += 1
                return bbox, confidence, 'template'
            else:
                self.is_tracking = False
                self.frames_since_detection = self.detection_interval
                self.stats['failures'] += 1
                return None, 0.0, 'none'

    def _detect_with_tflite(self, frame):
        """Run TFLite inference"""
        h, w = frame.shape[:2]

        # Preprocess
        resized = cv2.resize(frame, (self.img_size, self.img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize
        normalized = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (normalized - mean) / std

        # NCHW format
        input_tensor = np.transpose(normalized, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, 0).astype(np.float32)

        # Inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]['index'])

        pred = output[0]
        x_center, y_center, width, height, confidence = pred

        if confidence < self.confidence_threshold:
            return None, float(confidence)

        # Convert to pixels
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
        """Template matching (same as ONNX version)"""
        if self.template is None or self.last_bbox is None:
            return None, 0.0

        x, y, w, h = self.last_bbox
        margin = max(w, h) // 2
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)

        search_region = frame[y1:y2, x1:x2]

        if search_region.size == 0:
            return None, 0.0

        result = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val < self.template_threshold:
            return None, float(max_val)

        match_x = x1 + max_loc[0]
        match_y = y1 + max_loc[1]

        return (match_x, match_y, w, h), float(max_val)

    def _initialize_template(self, frame, bbox):
        x, y, w, h = bbox
        if w > 10 and h > 10:
            self.template = frame[y:y+h, x:x+w].copy()
            self.last_bbox = bbox
            self.is_tracking = True
            self.frames_since_detection = 0

    def reset(self):
        self.template = None
        self.last_bbox = None
        self.is_tracking = False
        self.frames_since_detection = 0

    def get_statistics(self):
        total = sum(self.stats.values())
        return {
            **self.stats,
            'total_frames': total,
            'tflite_percentage': self.stats['tflite_detections'] / total * 100 if total > 0 else 0,
        }
