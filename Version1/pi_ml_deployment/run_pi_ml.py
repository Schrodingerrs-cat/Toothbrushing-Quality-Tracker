"""
ML-based tracker for Raspberry Pi.
Auto-detects available runtime (ONNX or TFLite).
FIXED: Works over SSH without GUI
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

sys.path.append(str(Path(__file__).parent))

from core.brushing_session import BrushingSession


def detect_runtime():
    """Detect which ML runtime is available"""

    # Try ONNX first (easier to install)
    try:
        import onnxruntime
        return 'onnx'
    except ImportError:
        pass

    # Try TFLite (full version)
    try:
        import tensorflow as tf
        return 'tflite'
    except ImportError:
        pass

    # Try TFLite Runtime (lightweight version for Pi)
    try:
        import tflite_runtime.interpreter as tflite
        return 'tflite_runtime'
    except ImportError:
        pass

    return None


def cleanup_display():
    """Force cleanup of OpenCV windows"""
    try:
        cv2.destroyAllWindows()
        # Force window destruction multiple times (OpenCV quirk)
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


def main():
    parser = argparse.ArgumentParser(description='ML Toothbrush Tracker for Pi')
    parser.add_argument('--model', type=str, default=None,
                       help='Model path (auto-detected if not specified)')
    parser.add_argument('--runtime', type=str, choices=['onnx', 'tflite', 'auto'],
                       default='auto', help='ML runtime to use')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf_threshold', type=float, default=0.85)
    parser.add_argument('--save_results', type=str, default='session_results.json')
    parser.add_argument('--headless', action='store_true',
                       help='Run without display (SSH mode)')
    parser.add_argument('--save_detections', action='store_true',
                       help='Save detection frames with ground truth labels')
    parser.add_argument('--detection_dir', type=str, default='detections',
                       help='Directory to save detection images')

    args = parser.parse_args()

    # Register cleanup handler for proper exit
    atexit.register(cleanup_display)

    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        print("\n\nReceived interrupt signal, cleaning up...")
        cleanup_display()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Create detection directory if saving detections
    if args.save_detections:
        detection_dir = Path(args.detection_dir)
        detection_dir.mkdir(exist_ok=True)
        print(f"✓ Saving detections to: {detection_dir}")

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
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 15)

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Camera opened but no frames received")
        return

    if not cap.isOpened():
        print("ERROR: Camera not found")
        return

    print("✓ Camera ready (320x240)")

    if args.headless:
        print("✓ Running in headless mode (no display)")

    print("PRESS SPACEBAR TO START\n")

    fps_list = []
    frame_count = 0
    detection_count = 0
    last_save_time = time.time()

    # Non-blocking keyboard input for SSH
    with NonBlockingInput() as nbi:
        while True:
            start_time = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            # Track brush
            bbox, confidence, method = tracker.process_frame(frame)
            frame_count += 1

            # Save detection images with ground truth (every 2 seconds when detected)
            if args.save_detections and bbox and (time.time() - last_save_time) > 2.0:
                detection_count += 1
                timestamp = time.strftime("%Y%m%d_%H%M%S")

                # Create annotated image
                save_frame = frame.copy()
                x, y, w, h = bbox
                cv2.rectangle(save_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                # Add labels
                label = f"{method.upper()} conf={confidence:.3f}"
                cv2.putText(save_frame, label, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(save_frame, f"Frame: {frame_count}", (10, 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(save_frame, timestamp, (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                # Save image
                filename = f"det_{detection_count:04d}_{timestamp}_conf{confidence:.2f}.jpg"
                save_path = Path(args.detection_dir) / filename
                cv2.imwrite(str(save_path), save_frame)

                # Save metadata
                meta_path = Path(args.detection_dir) / f"det_{detection_count:04d}_{timestamp}_meta.json"
                metadata = {
                    'frame_number': frame_count,
                    'timestamp': timestamp,
                    'bbox': bbox,
                    'confidence': float(confidence),
                    'method': method,
                    'image_file': filename
                }
                with open(meta_path, 'w') as f:
                    json.dump(metadata, f, indent=2)

                last_save_time = time.time()
                print(f"✓ Saved detection #{detection_count}: {filename}")

            # Update session (only increments timer when brush is moving)
            status = session.update(frame, bbox)

            # Visualize (only if not headless)
            if not args.headless:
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

                cv2.namedWindow('Pi ML Tracker', cv2.WND_PROP_FULLSCREEN)
                cv2.setWindowProperty('Pi ML Tracker', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                cv2.imshow('Pi ML Tracker', vis)
                cv2.waitKey(1)  # Still need this for display refresh

            # Get keyboard input (non-blocking, works over SSH)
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

                    # Duration with percentage
                    duration_pct = (summary['duration'] / summary['duration_target']) * 100
                    print(f"Duration: {summary['duration']:.1f}s / {summary['duration_target']}s ({duration_pct:.1f}%)")
                    print(f"Duration met: {'✓' if summary['duration_met'] else '✗'}")

                    # Quadrant coverage with percentages
                    print("\nQuadrant Coverage:")
                    for quad, time_spent in summary['quadrant_times'].items():
                        pct = (time_spent / summary['quadrant_target']) * 100
                        met = '✓' if time_spent >= summary['quadrant_target'] else '✗'
                        bar_length = int(pct / 5)  # 20 chars = 100%
                        bar = '█' * bar_length + '░' * (20 - bar_length)
                        print(f"  {quad:12s}: {time_spent:5.1f}s / {summary['quadrant_target']:2.0f}s ({pct:5.1f}%) {bar} {met}")

                    print(f"\nCoverage met: {'✓' if summary['coverage_met'] else '✗'}")
                    print(f"Overall: {'✓ SUCCESS' if summary['overall_success'] else '✗ INCOMPLETE'}")

                    if args.save_detections:
                        print(f"\n✓ Saved {detection_count} detection images to {args.detection_dir}/")

                    print("="*60 + "\n")

                    with open(args.save_results, 'w') as f:
                        json.dump(summary, f, indent=2)
                    print(f"Results saved to: {args.save_results}")
                    print("\nPRESS SPACEBAR TO START NEW SESSION")
                else:
                    session.start_session()
                    print("\n✓ SESSION STARTED")
            elif key == 'r':
                tracker.reset()
                print("✓ Tracker reset")

            # Print status updates in headless mode
            if args.headless and status:
                elapsed = int(status['elapsed_time'])
                if elapsed % 10 == 0 and elapsed > 0:  # Print every 10 seconds
                    print(f"Session time: {elapsed}s | Quadrant: {status['current_quadrant']}")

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
