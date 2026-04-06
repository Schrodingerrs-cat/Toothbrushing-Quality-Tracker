"""
Wrist landmark for re-init when tracking is lost. Layer 4; runs only on failure.
"""
import cv2
try:
    import mediapipe as mp
    HAS_MP = hasattr(mp, "solutions") and getattr(mp.solutions, "hands", None) is not None
except ImportError:
    HAS_MP = False
    mp = None


class MediaPipeWristROI:
    def __init__(self, min_detection_confidence=0.5):
        self.min_conf = min_detection_confidence
        self._hands = None
        if HAS_MP and mp is not None:
            try:
                self._hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=min_detection_confidence,
                )
            except (AttributeError, Exception):
                self._hands = None

    def get_wrist_roi(self, frame, roi_size=160):
        """
        Returns (cx, cy) for wrist in frame coords, or None.
        Pipeline uses this as CNN ROI center on next frame.
        """
        if not HAS_MP or self._hands is None:
            return None
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None
        lm = results.multi_hand_landmarks[0]
        # Wrist landmark index is 0 in MediaPipe Hands
        wrist = lm.landmark[0]
        cx = int(wrist.x * w)
        cy = int(wrist.y * h)
        return (cx, cy)
