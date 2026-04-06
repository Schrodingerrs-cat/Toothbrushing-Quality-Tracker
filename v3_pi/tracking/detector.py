"""
CNN detection for RPi Zero 2W — TFLite only.
MobileNetV3-Small 160x160, grayscale with adaptive brightness.
"""
import numpy as np
import cv2
import time
from pathlib import Path

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
_clahe_strong = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
_gamma_lut = np.array([
    np.clip(255.0 * (i / 255.0) ** 0.6, 0, 255) for i in range(256)
], dtype=np.uint8)


def _adaptive_brighten(gray):
    mean_brightness = gray.mean()
    if mean_brightness < 80:
        gray = cv2.LUT(gray, _gamma_lut)
        return _clahe_strong.apply(gray)
    elif mean_brightness < 120:
        return _clahe_strong.apply(gray)
    else:
        return _clahe.apply(gray)


def preprocess(frame, size, roi=None, grayscale=True):
    if roi is not None:
        x, y, w, h = roi
        frame = frame[y : y + h, x : x + w]
    img = cv2.resize(frame, (size, size))
    if grayscale:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = _adaptive_brighten(gray)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(x, (2, 0, 1)).astype(np.float32)


class CNNDetector:
    def __init__(self, model_path, img_size=160, grayscale=True):
        self.model_path = Path(model_path)
        self.img_size = img_size
        self.grayscale = grayscale
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        with open(self.model_path, "rb") as f:
            model_bytes = f.read()

        self._interpreter = None
        last_err = None

        # Try LiteRT first, then tflite_runtime
        try:
            from ai_edge_litert import interpreter as litert_interpreter
            self._interpreter = litert_interpreter.Interpreter(
                model_content=model_bytes,
                experimental_delegates=[],
                experimental_op_resolver_type=litert_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            self._interpreter.allocate_tensors()
        except Exception as e:
            last_err = e
            self._interpreter = None

        if self._interpreter is None:
            try:
                import tflite_runtime.interpreter as tflite
                self._interpreter = tflite.Interpreter(
                    model_content=model_bytes,
                    experimental_delegates=[],
                )
                self._interpreter.allocate_tensors()
            except Exception as e:
                last_err = e
                self._interpreter = None

        if self._interpreter is None:
            raise RuntimeError(
                f"No TFLite runtime found. Install: pip install tflite-runtime\n"
                f"Or: pip install ai-edge-litert\nLast error: {last_err}"
            )

        self._input_idx = self._interpreter.get_input_details()[0]["index"]
        self._output_idx = self._interpreter.get_output_details()[0]["index"]
        self.last_inference_ms = 0.0

    def detect(self, frame, roi=None):
        h, w = frame.shape[:2]
        x = preprocess(frame, self.img_size, roi, grayscale=self.grayscale)
        x_batch = np.transpose(np.expand_dims(x, 0), (0, 2, 3, 1)).astype(np.float32)
        self._interpreter.set_tensor(self._input_idx, x_batch)
        t0 = time.perf_counter()
        self._interpreter.invoke()
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        out = self._interpreter.get_tensor(self._output_idx)[0]
        xc, yc, bw, bh, conf = out[0], out[1], out[2], out[3], float(out[4])
        if roi is not None:
            rx, ry, rw, rh = roi
            xc = rx + xc * rw
            yc = ry + yc * rh
            bw = bw * rw
            bh = bh * rh
        else:
            xc = xc * w
            yc = yc * h
            bw = bw * w
            bh = bh * h
        xi = max(0, int(xc - bw / 2))
        yi = max(0, int(yc - bh / 2))
        wi = min(int(bw), w - xi)
        hi = min(int(bh), h - yi)
        if wi <= 0 or hi <= 0:
            return None, float(out[4])
        return (xi, yi, wi, hi), float(out[4])
