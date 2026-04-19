"""Optional eye-blur for the recorded video stream.

Uses OpenCV's bundled Haar cascade (always available with opencv-python)
to find faces → eyes, then Gaussian-blurs the eye ROIs in place. We
intentionally avoid mediapipe here so the privacy feature has zero
extra install cost — non-technical operators should not have to debug
optional deps to enable it.

The blur runs *before* frames are written to the MP4, so there is no
raw, unblurred copy on disk when the toggle is on.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np


class EyeBlurrer:
    def __init__(self, kernel: int = 35) -> None:
        # Ensure odd kernel — required by GaussianBlur.
        self.kernel = kernel if kernel % 2 == 1 else kernel + 1
        face_xml = cv.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_xml = cv.data.haarcascades + "haarcascade_eye.xml"
        self._face = cv.CascadeClassifier(face_xml)
        self._eye = cv.CascadeClassifier(eye_xml)
        if self._face.empty() or self._eye.empty():
            raise RuntimeError("Haar cascades not available — check OpenCV install")

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Blur eye regions in-place. Returns the same frame for chaining."""
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        faces = self._face.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4,
                                            minSize=(80, 80))
        for (fx, fy, fw, fh) in faces:
            # Search only upper half of the face — eliminates mouth false-positives
            # from the eye cascade.
            face_top = gray[fy:fy + fh // 2, fx:fx + fw]
            eyes = self._eye.detectMultiScale(face_top, scaleFactor=1.1,
                                              minNeighbors=4, minSize=(20, 20))
            for (ex, ey, ew, eh) in eyes:
                # Pad a bit so blur covers eyebrows/lashes and prevents
                # identification by partial-eye recovery.
                pad = int(0.3 * eh)
                x0 = max(0, fx + ex - pad)
                y0 = max(0, fy + ey - pad)
                x1 = min(frame.shape[1], fx + ex + ew + pad)
                y1 = min(frame.shape[0], fy + ey + eh + pad)
                roi = frame[y0:y1, x0:x1]
                if roi.size == 0:
                    continue
                frame[y0:y1, x0:x1] = cv.GaussianBlur(roi, (self.kernel, self.kernel), 0)
        return frame
