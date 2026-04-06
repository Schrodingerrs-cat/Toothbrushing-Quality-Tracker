"""
ML-based tracker for Raspberry Pi.
Auto-detects available runtime (ONNX or TFLite).
"""

import cv2
import argparse
from pathlib import Path
import sys
import json
import time

sys.path.append(str(Path(__file__).parent))

from core.brushing_session import BrushingSession


def detect_runtime():
    """Detect which ML runtime is available"""

    # Try TFLite (full TensorFlow)
    try:
        import tensorflow as tf
        return 'tflite'
    except ImportError:
        pass

    # Try lightweight TFLite runtime (recommended for Pi)
    try:
        import tflite_runtime.interpreter as tflite
        return 'tflite_runtime'
    except ImportError:
        pass

    return None


def main():
    parser = argparse.ArgumentParser(description='ML Toothbrush Tracker for Pi')
    parser.add_argument('--model', type=str, default=None,
                       help='Model path (auto-detected if not specified)')
    parser.add_argument('--runtime', type=str, choices=['onnx', 'tflite', 'auto'],
                       default='auto', help='ML runtime to use')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf_threshold', type=float, default=0.85)
    parser.add_argument('--save_results', type=str, default='session_results.json')

    args = parser.parse_args()

    print("="*60)
    print("RASPBERRY PI ML TOOTHBRUSH TRACKER")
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
        print(f"Using specified runtime: {runtime.upper()}")

    # Auto-detect model path if not specified
    if args.model is None:
        if runtime == 'onnx':
            args.model = 'models/brush_detector.onnx'
        else:
            args.model = 'models/brush_detector.tflite'

    if not Path(args.model).exists():
        print(f"ERROR: Model not found: {args.model}")
        return

    print(f"Model: {args.model}")
    print("\nControls:")
    print("  SPACE - Start/Stop session")
    print("  'q'   - Quit")
    print("  'r'   - Reset tracker")
    print("="*60 + "\n")

    # Initialize tracker based on runtime
    if runtime == 'onnx':
        from tracking.onnx_tracker import ONNXBrushTracker
        tracker = ONNXBrushTracker(
            model_path=args.model,
            confidence_threshold=args.conf_threshold,
            detection_interval=60,
        )
    elif runtime in ['tflite', 'tflite_runtime']:
        from tracking.tflite_tracker import TFLiteBrushTracker
        tracker = TFLiteBrushTracker(
            model_path=args.model,
            confidence_threshold=args.conf_threshold,
            detection_interval=60,
        )

    # Initialize session manager
    session = BrushingSession(
        min_session_duration=120,
        quadrant_target_duration=30,
    )

    # Open camera
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 15)

    if not cap.isOpened():
        print("ERROR: Camera not found")
        return

    print("✓ Camera ready (320x240)")
    print("PRESS SPACEBAR TO START\n")

    fps_list = []

    while True:
        start_time = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        # Track brush
        bbox, confidence, method = tracker.process_frame(frame)

        # Update session (only increments timer when brush is moving)
        status = session.update(frame, bbox)

        # Visualize
        vis = frame.copy()

        # Draw bbox
        if bbox:
            x, y, w, h = bbox
            color = (0, 255, 0) if method in ['onnx', 'tflite'] else (0, 255, 255)
            cv2.rectangle(vis, (x, y), (x+w, y+h), color, 2)

            label = f"{method.upper()} ({confidence:.2f})"
            cv2.putText(vis, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Draw session overlay
        if status:
            vis = session.visualize_status(vis, status)
        else:
            cv2.putText(vis, "PRESS SPACEBAR TO START", (20, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # FPS counter
        fps = 1.0 / (time.time() - start_time + 1e-6)
        fps_list.append(fps)
        if len(fps_list) > 30:
            fps_list.pop(0)
        avg_fps = sum(fps_list) / len(fps_list)

        cv2.putText(vis, f"FPS: {avg_fps:.1f}", (5, 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Runtime indicator
        cv2.putText(vis, runtime.upper(), (5, 235),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        cv2.imshow('Pi ML Tracker', vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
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

                with open(args.save_results, 'w') as f:
                    json.dump(summary, f, indent=2)
                print(f"Results saved to: {args.save_results}")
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
