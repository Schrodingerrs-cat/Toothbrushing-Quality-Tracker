"""
Lightweight Kalman filter for bbox smoothing and short-term prediction.
State: [cx, cy, w, h, vx, vy] — center position, size, velocity.
Designed for RPi: uses only numpy, no heavy deps.
"""
import numpy as np


class BBoxKalmanFilter:
    """
    Simple constant-velocity Kalman filter for bounding box tracking.
    Smooths bbox jitter and provides short-term prediction when tracker is uncertain.
    """

    def __init__(self, process_noise=1e-2, measurement_noise=5e-2):
        # State: [cx, cy, w, h, vx, vy]
        self.dim_state = 6
        self.dim_meas = 4

        # State transition (constant velocity model)
        self.F = np.eye(self.dim_state, dtype=np.float32)
        self.F[0, 4] = 1.0  # cx += vx
        self.F[1, 5] = 1.0  # cy += vy

        # Measurement matrix (we observe cx, cy, w, h)
        self.H = np.zeros((self.dim_meas, self.dim_state), dtype=np.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Process noise
        self.Q = np.eye(self.dim_state, dtype=np.float32) * process_noise
        # Higher noise for velocity (less predictable)
        self.Q[4, 4] = process_noise * 4
        self.Q[5, 5] = process_noise * 4

        # Measurement noise
        self.R = np.eye(self.dim_meas, dtype=np.float32) * measurement_noise

        # State and covariance
        self.x = None  # state vector
        self.P = None  # covariance
        self._initialized = False

    @property
    def initialized(self):
        return self._initialized

    def init(self, bbox):
        """Initialize from bbox (x, y, w, h) in pixel coordinates."""
        x, y, w, h = bbox
        cx = x + w / 2.0
        cy = y + h / 2.0
        self.x = np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float32)
        self.P = np.eye(self.dim_state, dtype=np.float32) * 0.1
        # High initial uncertainty for velocity
        self.P[4, 4] = 1.0
        self.P[5, 5] = 1.0
        self._initialized = True

    def predict(self):
        """Predict next state. Returns predicted bbox (x, y, w, h)."""
        if not self._initialized:
            return None
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self._state_to_bbox()

    def update(self, bbox):
        """Update with measurement bbox (x, y, w, h). Returns filtered bbox."""
        if not self._initialized:
            self.init(bbox)
            return bbox

        x, y, w, h = bbox
        z = np.array([x + w / 2.0, y + h / 2.0, w, h], dtype=np.float32)

        # Innovation
        y_innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_innov
        self.P = (np.eye(self.dim_state) - K @ self.H) @ self.P

        return self._state_to_bbox()

    def predict_and_update(self, bbox):
        """Combined predict + update. Returns smoothed bbox."""
        self.predict()
        return self.update(bbox)

    def get_innovation(self, bbox):
        """
        Compute innovation magnitude (how far measurement is from prediction).
        Useful for detecting when tracking has diverged.
        Returns Mahalanobis-like distance.
        """
        if not self._initialized:
            return 0.0
        x, y, w, h = bbox
        z = np.array([x + w / 2.0, y + h / 2.0, w, h], dtype=np.float32)
        y_innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Simplified: use diagonal of S
        diag = np.diag(S).clip(min=1e-6)
        return float(np.sqrt(np.sum(y_innov ** 2 / diag)))

    def _state_to_bbox(self):
        """Convert internal state to (x, y, w, h) bbox."""
        cx, cy, w, h = self.x[0], self.x[1], max(1, self.x[2]), max(1, self.x[3])
        return (int(cx - w / 2), int(cy - h / 2), int(w), int(h))

    def reset(self):
        self.x = None
        self.P = None
        self._initialized = False
