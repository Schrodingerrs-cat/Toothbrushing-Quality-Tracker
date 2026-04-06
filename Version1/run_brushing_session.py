"""
Complete toothbrushing session with tracking and validation.
"""

import cv2
import argparse
from pathlib import Path
import sys
import json

sys.path.append(str(Path(__file__).parent))

from tracking.feature_tracker import FeatureBrushTracker
from core.brushing_session import BrushingSession


def main():
    parser = argparse.ArgumentParser(description='Toothbrushing session tracker')
    parser.add_argument('--model', type=str, default='models/checkpoints/best_model.pth')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf_threshold', type=float, default=0.85)
    parser.add_argument('--save_results', type=str, default=None,
                       help='Save session results to JSON file')

    args = parser.parse_args()

    print("="*60)
    print("TOOTHBRUSHING SESSION TRACKER")
    print("="*60)
    print("\nControls:")
    print("  SPACE - Start/Stop session")
    print("  'q'   - Quit")
    print("  'r'   - Reset tracker")
    print("\n" + "="*60)
    print("PRESS SPACEBAR TO START SESSION!")
    print("="*60 + "\n")

    # Initialize components
    tracker = FeatureBrushTracker(
        model_path=args.model,
        device=args.device,
        cnn_confidence_threshold=args.conf_threshold,
    )

    session = BrushingSession(
        min_session_duration=120,
        quadrant_target_duration=30,
    )

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("ERROR: Could not open camera")
        return

    print("✓ Camera opened")
    print("✓ Waiting for you to press SPACEBAR...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Track brush
        bbox, confidence, method = tracker.process_frame(frame)

        # Update session (only if active)
        status = session.update(frame, bbox)

        # Visualize
        vis = frame.copy()

        # Draw brush bbox
        if bbox is not None:
            x, y, w, h = bbox
            color = (0, 255, 0) if method == 'cnn' else (0, 255, 255)
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 3)
            label = f"{method.upper()} ({confidence:.2f})"
            cv2.putText(vis, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ALWAYS show session status overlay (even when not started)
        if status:
            # Session is active - show full stats
            vis = session.visualize_status(vis, status)
        else:
            # Session not started - show instruction
            h, w = vis.shape[:2]

            # Big instruction overlay
            overlay = vis.copy()
            cv2.rectangle(overlay, (w//4, h//3), (3*w//4, 2*h//3), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, vis, 0.3, 0, vis)

            # Text
            font = cv2.FONT_HERSHEY_SIMPLEX
            text1 = "Press SPACEBAR"
            text2 = "to start session"

            text_size1 = cv2.getTextSize(text1, font, 1.5, 3)[0]
            text_size2 = cv2.getTextSize(text2, font, 1.5, 3)[0]

            text_x1 = (w - text_size1[0]) // 2
            text_x2 = (w - text_size2[0]) // 2
            text_y1 = h // 2 - 20
            text_y2 = h // 2 + 40

            cv2.putText(vis, text1, (text_x1, text_y1), font, 1.5, (0, 255, 0), 3)
            cv2.putText(vis, text2, (text_x2, text_y2), font, 1.5, (0, 255, 0), 3)

        cv2.imshow('Brushing Session', vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):  # Spacebar
            if session.session_active:
                summary = session.end_session()
                print("\n" + "="*60)
                print("SESSION SUMMARY")
                print("="*60)
                print(f"Duration: {summary['duration']:.1f}s (target: {summary['duration_target']}s)")
                print(f"Duration met: {'✓' if summary['duration_met'] else '✗'}")
                print("\nQuadrant Coverage:")
                for quad, time_spent in summary['quadrant_times'].items():
                    met = '✓' if time_spent >= summary['quadrant_target'] else '✗'
                    print(f"  {quad}: {time_spent:.1f}s {met}")
                print(f"\nCoverage met: {'✓' if summary['coverage_met'] else '✗'}")
                print(f"Overall: {'✓ SUCCESS' if summary['overall_success'] else '✗ INCOMPLETE'}")
                print("="*60 + "\n")

                # Save results
                if args.save_results:
                    with open(args.save_results, 'w') as f:
                        json.dump(summary, f, indent=2)
                    print(f"Results saved to: {args.save_results}")

                print("\nPress SPACEBAR to start a new session, or 'q' to quit")
            else:
                session.start_session()
                print("\n" + "="*60)
                print("SESSION STARTED!")
                print("="*60)
                print("Requirements:")
                print("  - Total time: 120 seconds (2 minutes)")
                print("  - Coverage: 30 seconds per quadrant")
                print("  - UL = Upper Left")
                print("  - UR = Upper Right")
                print("  - LL = Lower Left")
                print("  - LR = Lower Right")
                print("\nBrush all 4 quadrants!")
                print("="*60 + "\n")
        elif key == ord('r'):
            tracker.reset()
            print("Tracker reset")

    cap.release()
    cv2.destroyAllWindows()

    # Final summary if session was active
    if session.session_active:
        summary = session.end_session()
        if summary and args.save_results:
            with open(args.save_results, 'w') as f:
                json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
