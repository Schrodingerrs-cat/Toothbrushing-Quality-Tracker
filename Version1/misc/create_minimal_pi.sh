#!/bin/bash

echo "Creating MINIMAL Raspberry Pi deployment..."

# Clean up
rm -rf pi_minimal
mkdir -p pi_minimal

# Copy ONLY essential files
echo "Copying essential files only..."

# Core session tracker
mkdir -p pi_minimal/core
cp core/__init__.py pi_minimal/core/
cp core/brushing_session.py pi_minimal/core/

# Classical tracker (NO CNN)
mkdir -p pi_minimal/tracking
cp tracking/__init__.py pi_minimal/tracking/

# Create simple classical tracker
cat > pi_minimal/tracking/simple_tracker.py << 'TRACKER_EOF'
"""
Simple color-based tracker for Pi. No neural networks.
"""
import cv2
import numpy as np

class SimpleBrushTracker:
    def __init__(self):
        self.last_bbox = None
        self.template = None
        
    def process_frame(self, frame):
        """Detect brush by color"""
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Detect bright colors (adjust these for your brush!)
        # Blue brush: (100, 150, 50) to (130, 255, 255)
        # Green brush: (40, 50, 50) to (80, 255, 255)
        # Red brush: (0, 100, 100) to (10, 255, 255)
        # Orange brush: (10, 100, 100) to (25, 255, 255)
        
        lower = np.array([10, 100, 100])  # Adjust for your brush color!
        upper = np.array([25, 255, 255])
        
        mask = cv2.inRange(hsv, lower, upper)
        
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, 0.0, 'none'
        
        # Get largest contour
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        if area < 300:  # Minimum area
            return None, 0.0, 'none'
        
        x, y, w, h = cv2.boundingRect(largest)
        return (x, y, w, h), 1.0, 'color'
    
    def reset(self):
        pass
    
    def get_statistics(self):
        return {'detections': 0}
TRACKER_EOF

# Main runner
cat > pi_minimal/run_pi.py << 'RUNNER_EOF'
"""
Minimal Pi runner - Uses system OpenCV only.
"""
import cv2
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from tracking.simple_tracker import SimpleBrushTracker
from core.brushing_session import BrushingSession

def main():
    print("="*60)
    print("RASPBERRY PI TOOTHBRUSH TRACKER")
    print("="*60)
    print("Using system OpenCV - No PyTorch needed!")
    print("\nControls:")
    print("  SPACE - Start/Stop session")
    print("  'q'   - Quit")
    print("="*60 + "\n")
    
    # Initialize
    tracker = SimpleBrushTracker()
    session = BrushingSession(
        min_session_duration=120,
        quadrant_target_duration=30,
    )
    
    # Open camera (low res for speed)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    
    if not cap.isOpened():
        print("ERROR: Camera not found")
        return
    
    print("✓ Camera ready")
    print("PRESS SPACEBAR TO START\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Track brush
        bbox, confidence, method = tracker.process_frame(frame)
        
        # Update session
        status = session.update(frame, bbox)
        
        # Visualize
        vis = frame.copy()
        
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        if status:
            vis = session.visualize_status(vis, status)
        else:
            cv2.putText(vis, "PRESS SPACEBAR", (30, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imshow('Pi Tracker', vis)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):
            if session.session_active:
                summary = session.end_session()
                print("\nSESSION COMPLETE!")
                print(f"Duration: {summary['duration']:.1f}s")
                print(f"Success: {summary['overall_success']}")
                
                with open('session_results.json', 'w') as f:
                    json.dump(summary, f, indent=2)
            else:
                session.start_session()
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
RUNNER_EOF

# README
cat > pi_minimal/README.md << 'README_EOF'
# Minimal Pi Deployment

NO installation needed! Uses system OpenCV.

## Run
```bash