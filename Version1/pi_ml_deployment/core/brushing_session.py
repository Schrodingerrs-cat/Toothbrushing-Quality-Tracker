"""
Complete toothbrushing session management.
Tracks:
- Brush detection and tracking
- Mouth quadrant coverage
- Session duration
- Brushing technique validation
"""

import cv2
import numpy as np
import time
from collections import deque
from pathlib import Path
import json


class BrushingSession:
    def __init__(
        self,
        min_session_duration=120,  # 2 minutes
        quadrant_target_duration=30,  # 30s per quadrant
        motion_history_size=90,  # 3 seconds at 30fps
        min_brushing_freq=1.5,  # Hz
        max_brushing_freq=5.0,  # Hz
    ):
        """
        Manages a complete toothbrushing session.

        Requirements:
        - Total duration: 120 seconds
        - Coverage: 30 seconds per quadrant (UL, UR, LL, LR)
        - Motion frequency: 1.5-5 Hz (brushing motion)
        """
        self.min_duration = min_session_duration
        self.quadrant_target = quadrant_target_duration
        self.history_size = motion_history_size
        self.min_freq = min_brushing_freq
        self.max_freq = max_brushing_freq

        # Session state
        self.session_active = False
        self.session_start_time = None
        self.session_end_time = None

        # Quadrant coverage tracking
        self.quadrant_times = {
            'UL': 0.0,  # Upper Left
            'UR': 0.0,  # Upper Right
            'LL': 0.0,  # Lower Left
            'LR': 0.0,  # Lower Right
        }
        self.current_quadrant = None
        self.last_update_time = None

        # Motion history per quadrant (for frequency analysis)
        self.motion_history = {
            'UL': deque(maxlen=motion_history_size),
            'UR': deque(maxlen=motion_history_size),
            'LL': deque(maxlen=motion_history_size),
            'LR': deque(maxlen=motion_history_size),
        }

        # Brush position history
        self.brush_positions = deque(maxlen=30)

        # Face detector for mouth region
        cascade_path = 'data/haarcascade_frontalface_default.xml'
	if not Path(cascade_path).exists():
    		# Fallback to system path
    		cascade_path = '/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'
	self.face_cascade = cv2.CascadeClassifier(cascade_path)

        

    def start_session(self):
        """Start a new brushing session"""
        self.session_active = True
        self.session_start_time = time.time()
        self.last_update_time = time.time()
        self.quadrant_times = {k: 0.0 for k in self.quadrant_times}
        self.current_quadrant = None
        print("✓ Brushing session started")

    def end_session(self):
        """End current session"""
        if self.session_active:
            self.session_end_time = time.time()
            self.session_active = False
            print("✓ Brushing session ended")
            return self.get_session_summary()
        return None

    def update(self, frame, brush_bbox):
        """
        Update session with new frame.
        Timer only increments when brush is moving.

        Args:
            frame: Current video frame
            brush_bbox: (x, y, w, h) or None

        Returns:
            status: dict with current session state
        """
        if not self.session_active:
            return None

        # Detect face and mouth region
        face_box = self._detect_face(frame)

        if face_box is None:
            # No face detected - pause tracking
            return self._get_status()

        mouth_box = self._get_mouth_region(face_box)

        # If brush is detected and in mouth region
        if brush_bbox is not None and self._is_near_mouth(brush_bbox, mouth_box):
            # Check if brush is moving
            bx, by, bw, bh = brush_bbox
            current_pos = (bx + bw//2, by + bh//2)

            # Store position
            current_time = time.time()
            self.brush_positions.append((current_pos[0], current_pos[1], current_time))

            # Calculate motion (only if we have history)
            is_moving = self._is_brush_moving()

            if is_moving:
                # Only increment timer when moving
                now = time.time()
                dt = now - self.last_update_time

                # Determine which quadrant
                quadrant = self._get_quadrant(brush_bbox, mouth_box)

                if quadrant:
                    self.quadrant_times[quadrant] += dt
                    self.current_quadrant = quadrant

                self.last_update_time = now
            else:
                # Not moving - just update timestamp but don't count time
                self.last_update_time = time.time()

        return self._get_status()

    def _is_brush_moving(self, motion_threshold=5.0):
        """
        Check if brush is moving (not stationary).

        Args:
            motion_threshold: Minimum pixel movement per frame

        Returns:
            bool: True if brush is moving
        """
        if len(self.brush_positions) < 5:  # Need at least 5 frames
            return True  # Assume moving initially

        # Get last 5 positions
        recent = list(self.brush_positions)[-5:]

        # Calculate average movement
        total_movement = 0
        for i in range(1, len(recent)):
            x1, y1, t1 = recent[i-1]
            x2, y2, t2 = recent[i]

            distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            total_movement += distance

        avg_movement = total_movement / (len(recent) - 1)

        return avg_movement > motion_threshold

    def _detect_face(self, frame):
        """Detect face in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))

        if len(faces) == 0:
            return None

        # Return largest face
        return max(faces, key=lambda box: box[2] * box[3])

    def _get_mouth_region(self, face_box):
        """Get mouth region from face box"""
        fx, fy, fw, fh = face_box

        # Mouth is in bottom 40% of face
        mouth_y = fy + int(fh * 0.6)
        mouth_h = int(fh * 0.4)

        return (fx, mouth_y, fw, mouth_h)

    def _is_near_mouth(self, brush_bbox, mouth_box):
        """Check if brush is near mouth region"""
        bx, by, bw, bh = brush_bbox
        mx, my, mw, mh = mouth_box

        # Brush center
        brush_cx = bx + bw // 2
        brush_cy = by + bh // 2

        # Expand mouth region by 50%
        margin = max(mw, mh) // 2

        if (mx - margin < brush_cx < mx + mw + margin and
            my - margin < brush_cy < my + mh + margin):
            return True

        return False

    def _get_quadrant(self, brush_bbox, mouth_box):
        """Determine which mouth quadrant the brush is in"""
        bx, by, bw, bh = brush_bbox
        mx, my, mw, mh = mouth_box

        # Brush center
        brush_cx = bx + bw // 2
        brush_cy = by + bh // 2

        # Mouth center
        mouth_cx = mx + mw // 2
        mouth_cy = my + mh // 2

        # Determine quadrant
        is_upper = brush_cy < mouth_cy
        is_left = brush_cx < mouth_cx

        if is_upper and is_left:
            return 'UL'
        elif is_upper and not is_left:
            return 'UR'
        elif not is_upper and is_left:
            return 'LL'
        else:
            return 'LR'

    def _get_status(self):
        """Get current session status"""
        if not self.session_active:
            return None

        elapsed = time.time() - self.session_start_time

        # Calculate progress
        total_progress = min(1.0, elapsed / self.min_duration)

        quadrant_progress = {}
        for quad, time_spent in self.quadrant_times.items():
            quadrant_progress[quad] = min(1.0, time_spent / self.quadrant_target)

        # Check completion
        is_complete = (
            elapsed >= self.min_duration and
            all(t >= self.quadrant_target for t in self.quadrant_times.values())
        )

        return {
            'active': self.session_active,
            'elapsed': elapsed,
            'total_progress': total_progress,
            'current_quadrant': self.current_quadrant,
            'quadrant_times': dict(self.quadrant_times),
            'quadrant_progress': quadrant_progress,
            'is_complete': is_complete,
        }

    def get_session_summary(self):
        """Get complete session summary"""
        if self.session_start_time is None:
            return None

        duration = (self.session_end_time or time.time()) - self.session_start_time

        # Check if requirements met
        duration_met = duration >= self.min_duration
        coverage_met = all(t >= self.quadrant_target for t in self.quadrant_times.values())

        return {
            'duration': duration,
            'duration_target': self.min_duration,
            'duration_met': duration_met,
            'quadrant_times': dict(self.quadrant_times),
            'quadrant_target': self.quadrant_target,
            'coverage_met': coverage_met,
            'overall_success': duration_met and coverage_met,
        }

    def visualize_status(self, frame, status):
        """Draw session status on frame"""
        if status is None:
            return frame

        vis = frame.copy()
        h, w = vis.shape[:2]

        # Semi-transparent overlay for stats
        overlay = vis.copy()
        cv2.rectangle(overlay, (10, 10), (350, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, vis, 0.4, 0, vis)

        # Session timer
        elapsed = status['elapsed']
        target = self.min_duration
        timer_text = f"Time: {int(elapsed)}s / {int(target)}s"
        cv2.putText(vis, timer_text, (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Progress bar
        bar_w = 320
        bar_h = 20
        cv2.rectangle(vis, (20, 50), (20 + bar_w, 50 + bar_h), (100, 100, 100), 2)
        fill_w = int(bar_w * status['total_progress'])
        cv2.rectangle(vis, (20, 50), (20 + fill_w, 50 + bar_h), (0, 255, 0), -1)

        # Quadrant coverage
        y_offset = 90
        for quad in ['UL', 'UR', 'LL', 'LR']:
            time_spent = status['quadrant_times'][quad]
            progress = status['quadrant_progress'][quad]

            # Color: green if complete, white otherwise
            color = (0, 255, 0) if progress >= 1.0 else (255, 255, 255)

            text = f"{quad}: {int(time_spent)}s ({int(progress*100)}%)"
            cv2.putText(vis, text, (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25

        # Current quadrant highlight
        if status['current_quadrant']:
            cv2.putText(vis, f"Current: {status['current_quadrant']}", (20, 190),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Completion status
        if status['is_complete']:
            cv2.putText(vis, "SESSION COMPLETE!", (w//2 - 150, h - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        return vis


def format_duration(seconds):
    """Format duration as MM:SS"""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"
