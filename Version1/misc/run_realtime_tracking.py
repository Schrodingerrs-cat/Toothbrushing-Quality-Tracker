
"""
Real-time toothbrush tracking using hybrid CNN + template matching.
"""

import cv2
import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from tracking.hybrid_tracker import HybridBrushTracker


def main():
    parser = argparse.ArgumentParser(description='Real-time toothbrush tracking')
    parser.add_argument('--model', type=str, default='models/checkpoints/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--device', type=str, default='cuda',
                       help='cuda or cpu')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index')
    parser.add_argument('--conf_threshold', type=float, default=0.7,
                       help='CNN confidence threshold')
    
    args = parser.parse_args()
    
    print("="*60)
    print("REAL-TIME TOOTHBRUSH TRACKING")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Confidence threshold: {args.conf_threshold}")
    print("\nControls:")
    print("  'q' - Quit")
    print("  'r' - Reset tracker")
    print("  's' - Show statistics")
    print("="*60)
    
    # Initialize tracker
    tracker = HybridBrushTracker(
        model_path=args.model,
        device=args.device,
        detection_interval=30,
        cnn_confidence_threshold=args.conf_threshold,
    )
    
    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Could not open camera")
        return
    
    fps_counter = []
    import time
    
    while True:
        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            break
        
        # Track
        bbox, confidence, method = tracker.process_frame(frame)
        
        # Visualize
        vis = frame.copy()
        
        if bbox is not None:
            x, y, w, h = bbox
            
            # Color based on method
            color = {
                'cnn': (0, 255, 0),      # Green for CNN
                'template': (255, 255, 0), # Cyan for template
                'none': (0, 0, 255),      # Red for none
            }[method]
            
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)
            
            # Label
            label = f"{method.upper()} ({confidence:.2f})"
            cv2.putText(vis, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # FPS
        fps = 1.0 / (time.time() - start_time + 1e-6)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)
        
        cv2.putText(vis, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show
        cv2.imshow('Toothbrush Tracker', vis)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('r'):
            tracker.reset()
            print("Tracker reset")
        elif key == ord('s'):
            stats = tracker.get_statistics()
            print("\n" + "="*60)
            print("TRACKING STATISTICS")
            print("="*60)
            for k, v in stats.items():
                print(f"{k:20s}: {v}")
            print("="*60 + "\n")
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Final stats
    stats = tracker.get_statistics()
    print("\n" + "="*60)
    print("FINAL STATISTICS")
    print("="*60)
    for k, v in stats.items():
        print(f"{k:20s}: {v}")
    print("="*60)


if __name__ == '__main__':
    main()