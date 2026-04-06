"""
CNN-only detection: ONNX or TFLite. No tracking. Used by pipeline as Layer 1.
"""
import numpy as np
import cv2
from pathlib import Path

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


_clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
_clahe_strong = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))

# Pre-compute gamma LUT for brightness correction (gamma < 1 brightens)
_gamma_lut = np.array([
    np.clip(255.0 * (i / 255.0) ** 0.6, 0, 255) for i in range(256)
], dtype=np.uint8)


def _adaptive_brighten(gray):
    """Brighten dark frames with gamma correction so the model sees
    brightness levels closer to the well-lit training distribution."""
    mean_brightness = gray.mean()
    if mean_brightness < 80:
        # Dark frame — apply gamma correction + strong CLAHE
        gray = cv2.LUT(gray, _gamma_lut)
        return _clahe_strong.apply(gray)
    elif mean_brightness < 120:
        # Slightly dim — just stronger CLAHE
        return _clahe_strong.apply(gray)
    else:
        # Well-lit — normal CLAHE
        return _clahe.apply(gray)


def preprocess(frame, size, roi=None, grayscale=False):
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
    def __init__(self, model_path, img_size=224, grayscale=True):
        self.model_path = Path(model_path)
        self.img_size = img_size
        self.grayscale = grayscale
        self._session = None
        self._interpreter = None
        self._input_idx = None
        self._output_idx = None
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if self.model_path.is_dir():
            raise ValueError(
                f"Model path is a directory: {self.model_path}. "
                "Point to a .tflite or .onnx file (e.g. models/detector_mobilenet_float32.tflite)."
            )
        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            import onnxruntime as ort
            self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
        elif suffix == ".tflite":
            # Create a TFLite interpreter.
            #
            # Important environment constraints we handle:
            # - Some `tflite_runtime` wheels are built against NumPy 1.x and will
            #   crash on NumPy 2.x with `_ARRAY_API not found`.
            # - Default delegates (XNNPACK) can fail to prepare on some INT8 models.
            #
            # Strategy:
            # - Prefer LiteRT (`ai_edge_litert`) if available, and disable default
            #   delegates via BUILTIN_WITHOUT_DEFAULT_DELEGATES.
            # - Otherwise try tflite_runtime (only if NumPy < 2).
            # - Otherwise fall back to tf.lite.
            with open(self.model_path, "rb") as f:
                model_bytes = f.read()

            last_err = None

            # (1) LiteRT (recommended)
            try:
                from ai_edge_litert import interpreter as litert_interpreter
            except Exception:
                litert_interpreter = None
            if litert_interpreter is not None:
                try:
                    self._interpreter = litert_interpreter.Interpreter(
                        model_content=model_bytes,
                        experimental_delegates=[],
                        experimental_op_resolver_type=litert_interpreter.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                    )
                    self._interpreter.allocate_tensors()
                except Exception as e:
                    last_err = e
                    self._interpreter = None

            # (2) tflite_runtime (only safe on NumPy 1.x)
            if self._interpreter is None:
                try:
                    np_major = int(str(np.__version__).split(".", 1)[0])
                except Exception:
                    np_major = 2
                if np_major < 2:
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

            # (3) tf.lite fallback
            if self._interpreter is None:
                try:
                    import tensorflow as tf
                    self._interpreter = tf.lite.Interpreter(
                        model_content=model_bytes,
                        experimental_delegates=[],
                    )
                    self._interpreter.allocate_tensors()
                except Exception as e:
                    last_err = e
                    self._interpreter = None

            if self._interpreter is None:
                raise RuntimeError(f"Failed to create TFLite interpreter: {last_err}")

            self._input_idx = self._interpreter.get_input_details()[0]["index"]
            self._output_idx = self._interpreter.get_output_details()[0]["index"]
        else:
            raise ValueError("Model must be .onnx or .tflite")

    def detect(self, frame, roi=None):
        """
        Returns (bbox_pixels, confidence) or (None, float).
        bbox_pixels: (x, y, w, h) in frame coordinates.
        """
        h, w = frame.shape[:2]
        x = preprocess(frame, self.img_size, roi, grayscale=self.grayscale)
        x_batch = np.expand_dims(x, 0)  # (1, 3, H, W) NCHW
        if self._session is not None:
            out = self._session.run(None, {self._input_name: x_batch})[0][0]
        else:
            # TFLite (onnx2tf) expects NHWC
            x_batch = np.transpose(x_batch, (0, 2, 3, 1)).astype(np.float32)
            self._interpreter.set_tensor(self._input_idx, x_batch)
            self._interpreter.invoke()
            out = self._interpreter.get_tensor(self._output_idx)[0]
        xc, yc, bw, bh, conf = out[0], out[1], out[2], out[3], float(out[4])
        if roi is not None:
            rx, ry, rw, rh = roi
            # Model output is normalized [0,1]; map to roi then to frame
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
