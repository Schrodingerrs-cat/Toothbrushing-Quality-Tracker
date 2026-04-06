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
