"""
Neural network detection with ROI constraint
Uses haar cascade for face detection (works on Pi)
OR manual ROI if no face detected
"""
import os
os.environ["OPENCV_VIDEOIO_PRIORITY_GSTREAMER"] = "0"

import cv2
import argparse
from pathlib import Path
import sys
import json
import time
import select
import tty
import termios
import signal
import atexit
import numpy as np
from collections import deque

sys.path.append(str(Path(__file__).parent))

from core.brushing_session import BrushingSession


def cleanup_display():
    """Force cleanup of OpenCV windows"""
    try:
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
    except:
        pass


class NonBlockingInput:
    """Get keyboard input without blocking (works over SSH)"""
    def __init__(self):
        self.old_settings = None

    def __enter__(self):
        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, type, value, traceback):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def get_key(self):
        """Get a key press if available (non-blocking)"""
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
        return None


def detect_runtime():
    """Detect which ML runtime is available"""
    try:
        import onnxruntime
        return 'onnx'
    except ImportError:
        pass

    try:
        import tensorflow as tf
        return 'tflite'
    except ImportError:
        pass

    try:
        import tflite_runtime.interpreter as tflite
        return 'tflite_runtime'
    except ImportError:
        pass

    return None


def find_haar_cascade():
    """Find Haar cascade file across different OpenCV installations"""
    # Try cv2.data first (pip opencv-python)
    try:
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if Path(cascade_path).exists():
            return cascade_path
    except AttributeError:
        pass

    # Try common system paths (apt python3-opencv)
    common_paths = [
        '/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml',
        '/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml',
        '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_default.xml',
        '/usr/local/share/OpenCV/haarcascades/haarcascade_frontalface_default.xml',
    ]

    for path in common_paths:
        if Path(path).exists():
            return path

    return None


class HaarFaceROI:
    """Simple face detection using OpenCV's Haar Cascade (works on Pi!)"""
    def __init__(self, roi_scale=1.8):
        # Find cascade file
        cascade_path = find_haar_cascade()

        if cascade_path is None:
            print("WARNING: Could not find Haar cascade file")
            print("Face detection will be disabled, using fallback ROI")
            self.face_cascade = None
        else:
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                print("WARNING: Could not load face cascade")
                self.face_cascade = None
            else:
                print(f"✓ Loaded face cascade from: {cascade_path}")

        self.roi_scale = roi_scale
        self.last_face = None
        self.face_lost_frames = 0
        self.max_face_lost = 30  # Use last known face for 30 frames

    def get_mouth_roi(self, frame):
        """
        Get mouth ROI from face detection
        Returns: (x, y, w, h) or None
        """
        h, w = frame.shape[:2]

        # If no face detector, use fallback ROI (bottom 60% of frame)
        if self.face_cascade is None:
            return (0, int(h * 0.4), w, int(h * 0.6))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) > 0:
            # Use first/largest face
            fx, fy, fw, fh = faces[0]
            self.last_face = (fx, fy, fw, fh)
            self.face_lost_frames = 0
        elif self.last_face is not None and self.face_lost_frames < self.max_face_lost:
            # Use last known face position
            fx, fy, fw, fh = self.last_face
            self.face_lost_frames += 1
        else:
            # No face - use bottom 60% of frame (person likely centered)
            return (0, int(h * 0.4), w, int(h * 0.6))

        # Extract mouth region (lower portion of face)
        mouth_y = fy + int(fh * 0.55)  # Start at 55% down the face
        mouth_h = int(fh * 0.6)         # Take bottom 60% of face

        # Expand horizontally for brush movement
        mouth_x = max(0, fx - int(fw * 0.4))
        mouth_w = min(w - mouth_x, int(fw * self.roi_scale))

        # Clamp to frame bounds
        mouth_y = max(0, mouth_y)
        mouth_h = min(h - mouth_y, mouth_h)

        return (mouth_x, mouth_y, mouth_w, mouth_h)


class ROIConstrainedMLTracker:
    """
    ML tracker that ONLY runs detection in mouth ROI
    Much faster than full-frame detection
    """
    def __init__(self, ml_tracker, roi_detector, detection_interval=5):
        self.ml_tracker = ml_tracker  # ONNX or TFLite tracker
        self.roi_detector = roi_detector  # Face ROI detector
        self.detection_interval = detection_interval
        self.frame_count = 0
        self.roi_bbox = None

        # ORB for tracking between ML detections
        self.orb = cv2.ORB_create(nfeatures=300)
        self.bf_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev_roi_gray = None
        self.prev_kp = None
        self.prev_desc = None
        self.last_bbox_in_roi = None

        self.trail = deque(maxlen=30)

        # Stats
        self.ml_detections = 0
        self.orb_tracks = 0
        self.roi_only_frames = 0

    def process_frame(self, frame):
        """
        Main processing:
        1. Get mouth ROI
        2. Run ML detection in ROI (every N frames)
        3. Use ORB tracking between ML detections
        """
        self.frame_count += 1

        # Get mouth ROI
        self.roi_bbox = self.roi_detector.get_mouth_roi(frame)

        if self.roi_bbox is None:
            return None, 0.0, 'no_roi'

        rx, ry, rw, rh = self.roi_bbox
        roi = frame[ry:ry+rh, rx:rx+rw].copy()
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        bbox_in_roi = None
        method = 'none'
        confidence = 0.0

        # Run ML detection every N frames
        if self.frame_count % self.detection_interval == 0:
            # CRITICAL: Pass ROI to ML detector
            ml_bbox, ml_conf, ml_method = self.ml_tracker.process_frame(roi)

            if ml_bbox:
                bbox_in_roi = ml_bbox
                confidence = ml_conf
                method = f'ml_{ml_method}'
                self.ml_detections += 1

                # Update ORB features for tracking
                bx, by, bw, bh = ml_bbox
                brush_region = roi_gray[by:by+bh, bx:bx+bw]
                if brush_region.size > 0:
                    kp, desc = self.orb.detectAndCompute(brush_region, None)
                    if desc is not None:
                        self.prev_kp = [cv2.KeyPoint(kp[i].pt[0] + bx, kp[i].pt[1] + by,
                                                      kp[i].size) for i in range(len(kp))]
                        self.prev_desc = desc
                        self.last_bbox_in_roi = ml_bbox

        # Between ML detections, use ORB tracking
        else:
            if self.last_bbox_in_roi and self.prev_desc is not None:
                tracked_bbox = self._track_orb(roi_gray)
                if tracked_bbox:
                    bbox_in_roi = tracked_bbox
                    confidence = 0.85
                    method = 'orb'
                    self.orb_tracks += 1

        # Store state
        self.prev_roi_gray = roi_gray

        # Convert bbox from ROI coords to frame coords
        if bbox_in_roi:
            bx, by, bw, bh = bbox_in_roi
            frame_bbox = (rx + bx, ry + by, bw, bh)

            # Add to trail
            cx = rx + bx + bw // 2
            cy = ry + by + bh // 2
            self.trail.append((cx, cy))

            self.roi_only_frames += 1
            return frame_bbox, confidence, method

        return None, 0.0, method

    def _track_orb(self, roi_gray):
        """Track using ORB features"""
        if self.prev_desc is None or self.prev_kp is None:
            return None

        kp, desc = self.orb.detectAndCompute(roi_gray, None)

        if desc is None or len(kp) < 5:
            return None

        matches = self.bf_matcher.match(self.prev_desc, desc)

        if len(matches) < 3:
            return None

        # Calculate motion
        prev_pts = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
        curr_pts = np.float32([kp[m.trainIdx].pt for m in matches])

        dx = np.median(curr_pts[:, 0] - prev_pts[:, 0])
        dy = np.median(curr_pts[:, 1] - prev_pts[:, 1])

        # Apply to last bbox
        x, y, w, h = self.last_bbox_in_roi
        new_x = int(np.clip(x + dx, 0, roi_gray.shape[1] - w))
        new_y = int(np.clip(y + dy, 0, roi_gray.shape[0] - h))

        return (new_x, new_y, w, h)

    def get_roi(self):
        return self.roi_bbox

    def get_trail(self):
        return list(self.trail)

    def reset(self):
        self.ml_tracker.reset()
        self.prev_roi_gray = None
        self.prev_kp = None
        self.prev_desc = None
        self.last_bbox_in_roi = None
        self.trail.clear()

    def get_statistics(self):
        ml_pct = (self.ml_detections / max(1, self.frame_count)) * 100
        orb_pct = (self.orb_tracks / max(1, self.frame_count)) * 100
        roi_pct = (self.roi_only_frames / max(1, self.frame_count)) * 100

        return {
            'total_frames': self.frame_count,
            'ml_detections': self.ml_detections,
            'orb_tracking': self.orb_tracks,
            'ml_percentage': f"{ml_pct:.1f}%",
            'orb_percentage': f"{orb_pct:.1f}%",
            'roi_success_rate': f"{roi_pct:.1f}%",
        }


def main():
    parser = argparse.ArgumentParser(description='ROI-Constrained ML Tracker')
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--runtime', type=str, choices=['onnx', 'tflite', 'auto'],
                       default='auto')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf_threshold', type=float, default=0.85)
    parser.add_argument('--detection_interval', type=int, default=5,
                       help='Run ML detection every N frames (1=every frame, 5=every 5th)')
    parser.add_argument('--save_results', type=str, default='session_results.json')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no_flip', action='store_true')

    args = parser.parse_args()

    atexit.register(cleanup_display)

    def signal_handler(sig, frame):
        print("\n\nReceived interrupt signal, cleaning up...")
        cleanup_display()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print("="*60)
    print("ROI-CONSTRAINED ML TRACKER (Neural Net in Mouth Region Only)")
    print("="*60)

    # Detect runtime
    if args.runtime == 'auto':
        runtime = detect_runtime()
        if runtime is None:
            print("ERROR: No ML runtime found!")
            print("\nInstall one of:")
            print("  ONNX:   pip3 install onnxruntime --break-system-packages")
            print("  TFLite: sudo apt install python3-tensorflow")
            return
        print(f"✓ Detected runtime: {runtime.upper()}")
    else:
        runtime = args.runtime

    # Auto-detect model
    if args.model is None:
        if runtime == 'onnx':
            args.model = 'models/brush_detector.onnx'
        else:
            args.model = 'models/brush_detector.tflite'

    if not Path(args.model).exists():
        print(f"ERROR: Model not found: {args.model}")
        return

    print(f"Model: {args.model}")
    print(f"ML detection interval: every {args.detection_interval} frames")
    print("\nControls:")
    print("  SPACE - Start/Stop session")
    print("  'q'   - Quit")
    print("  'r'   - Reset tracker")
    print("="*60 + "\n")

    # Initialize base ML tracker
    if runtime == 'onnx':
        from tracking.onnx_tracker import ONNXBrushTracker
        base_tracker = ONNXBrushTracker(
            model_path=args.model,
            confidence_threshold=args.conf_threshold,
            detection_interval=1,  # We control interval in ROI wrapper
        )
    elif runtime in ['tflite', 'tflite_runtime']:
        from tracking.tflite_tracker import TFLiteBrushTracker
        base_tracker = TFLiteBrushTracker(
            model_path=args.model,
            confidence_threshold=args.conf_threshold,
            detection_interval=1,
        )

    # Wrap with ROI constraint
    roi_detector = HaarFaceROI(roi_scale=1.8)
    tracker = ROIConstrainedMLTracker(
        ml_tracker=base_tracker,
        roi_detector=roi_detector,
        detection_interval=args.detection_interval
    )

    # Initialize session
    session = BrushingSession(
        min_session_duration=120,
        quadrant_target_duration=30,
    )

    # Open camera
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read from camera")
        return

    print("✓ Camera ready (320x240)")

    if args.headless:
        print("✓ Running in headless mode")
    else:
        print("✓ Fullscreen display mode")
        cv2.namedWindow('ROI ML Tracker', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('ROI ML Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("PRESS SPACEBAR TO START\n")

    fps_list = []

    with NonBlockingInput() as nbi:
        while True:
            start_time = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            # Track brush (ML only runs in ROI!)
            bbox, confidence, method = tracker.process_frame(frame)

            # Update session
            status = session.update(frame, bbox)

            # Visualize
            if not args.headless:
                vis = frame.copy()

                # Draw mouth ROI (purple box)
                roi = tracker.get_roi()
                if roi:
                    mx, my, mw, mh = roi
                    cv2.rectangle(vis, (mx, my), (mx+mw, my+mh), (255, 0, 255), 1)
                    cv2.putText(vis, "ML ROI", (mx+5, my+15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

                # Draw brush bbox
                if bbox:
                    x, y, w, h = bbox
                    color = (0, 255, 0) if 'ml' in method else (0, 255, 255)
                    cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
                    label = f"{method.upper()} ({confidence:.2f})"
                    cv2.putText(vis, label, (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                # Draw trail
                trail = tracker.get_trail()
                for i in range(1, len(trail)):
                    thickness = int(np.sqrt(30 / float(i + 1)) * 2.5)
                    cv2.line(vis, trail[i-1], trail[i], (0, 255, 255), thickness)

                # Draw session
                if status:
                    vis = session.visualize_status(vis, status)
                else:
                    cv2.putText(vis, "PRESS SPACEBAR TO START", (20, 120),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

                # FPS
                fps = 1.0 / (time.time() - start_time + 1e-6)
                fps_list.append(fps)
                if len(fps_list) > 30:
                    fps_list.pop(0)
                avg_fps = sum(fps_list) / len(fps_list)

                cv2.putText(vis, f"FPS: {avg_fps:.1f}", (5, 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(vis, f"{runtime.upper()} (ROI only)", (5, 235),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

                cv2.imshow('ROI ML Tracker', vis)
                cv2.waitKey(1)

            # Keyboard input
            key = nbi.get_key()

            if key == 'q':
                print("\nQuitting...")
                break
            elif key == ' ':
                if session.session_active:
                    summary = session.end_session()
                    print("\n" + "="*60)
                    print("SESSION SUMMARY")
                    print("="*60)

                    duration_pct = (summary['duration'] / summary['duration_target']) * 100
                    print(f"Duration: {summary['duration']:.1f}s / {summary['duration_target']}s ({duration_pct:.1f}%)")

                    print("\nQuadrant Coverage:")
                    for quad, time_spent in summary['quadrant_times'].items():
                        pct = (time_spent / summary['quadrant_target']) * 100
                        met = '✓' if time_spent >= summary['quadrant_target'] else '✗'
                        bar_length = int(pct / 5)
                        bar = '█' * bar_length + '░' * (20 - bar_length)
                        print(f"  {quad:12s}: {time_spent:5.1f}s ({pct:5.1f}%) {bar} {met}")

                    print(f"\nOverall: {'✓ SUCCESS' if summary['overall_success'] else '✗ INCOMPLETE'}")
                    print("="*60 + "\n")

                    with open(args.save_results, 'w') as f:
                        json.dump(summary, f, indent=2)
                    print(f"Results saved to: {args.save_results}\n")
                else:
                    session.start_session()
                    print("\n✓ SESSION STARTED")
            elif key == 'r':
                tracker.reset()
                print("✓ Tracker reset")

    cap.release()
    cleanup_display()

    # Final stats
    stats = tracker.get_statistics()
    print("\n" + "="*60)
    print("TRACKING STATISTICS")
    print("="*60)
    for k, v in stats.items():
        print(f"{k:20s}: {v}")
    print("="*60)


if __name__ == '__main__':
    main()
