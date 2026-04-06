"""
Run CNN-based tracking on Raspberry Pi.
WARNING: Very slow on Pi Zero 2 W (~2 FPS with CNN, 15 FPS with template)
"""

import cv2
import argparse
from pathlib import Path
import sys
import json
import time

sys.path.append(str(Path(__file__).parent))

from tracking.pi_cnn_tracker import PiCNNTracker
from core.brushing_session import BrushingSession


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='models/pi_model.pth',
                       help='Path to TorchScript model')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf_threshold', type=float, default=0.85)
    parser.add_argument('--save_results', type=str, default='session_results.json')

    args = parser.parse_args()

    print("="*60)
    print("RASPBERRY PI CNN TRACKER")
    print("="*60)
    print("⚠️  WARNING: CNN is SLOW on Pi Zero 2 W")
    print("    Expected: ~2 FPS during detection")
    print("              ~15 FPS during template tracking")
    print("\nControls:")
    print("  SPACE - Start/Stop session")
    print("  'q'   - Quit")
    print("  'r'   - Reset tracker")
    print("="*60 + "\n")

    # Initialize
    tracker = PiCNNTracker(
        model_path=args.model,
        confidence_threshold=args.conf_threshold,
        detection_interval=60,  # Detect every 60 frames to stay fast
    )

    session = BrushingSession(
        min_session_duration=120,
        quadrant_target_duration=30,
    )

    # Open camera with low resolution for speed
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 15)

    if not cap.isOpened():
        print("ERROR: Camera failed")
        return

    print("✓ Camera ready (320x240)")
    print("PRESS SPACEBAR TO START\n")

    fps_list = []

    while True:
        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        # Track
        bbox, confidence, method = tracker.process_frame(frame)

        # Update session (only increments when moving)
        status = session.update(frame, bbox)

        # Visualize
        vis = frame.copy()

        # Draw bbox
        if bbox:
            x, y, w, h = bbox
            color = (0, 255, 0) if method == 'cnn' else (0, 255, 255)
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)

            label = f"{method.upper()}"
            cv2.putText(vis, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Draw session overlay
        if status:
            vis = session.visualize_status(vis, status)
        else:
            cv2.putText(vis, "PRESS SPACEBAR", (30, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # FPS counter
        fps = 1.0 / (time.time() - start_time + 1e-6)
        fps_list.append(fps)
        if len(fps_list) > 30:
            fps_list.pop(0)
        avg_fps = sum(fps_list) / len(fps_list)

        cv2.putText(vis, f"FPS: {avg_fps:.1f}", (5, 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.imshow('Pi CNN Tracker', vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            if session.session_active:
                summary = session.end_session()
                print("\nSESSION COMPLETE!")
                print(f"Duration: {summary['duration']:.1f}s")
                print(f"Success: {summary['overall_success']}")

                with open(args.save_results, 'w') as f:
                    json.dump(summary, f, indent=2)
                print(f"Saved to: {args.save_results}")
            else:
                session.start_session()
                print("\n✓ SESSION STARTED")
        elif key == ord('r'):
            tracker.reset()
            print("Tracker reset")

    cap.release()
    cv2.destroyAllWindows()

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
