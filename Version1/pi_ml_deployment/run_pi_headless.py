"""
Headless tracker for Raspberry Pi - no display needed.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--runtime', type=str, default='auto')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--conf_threshold', type=float, default=0.7)
    parser.add_argument('--duration', type=int, default=120)
    parser.add_argument('--save_results', type=str, default='session_results.json')
    
    args = parser.parse_args()
    
    print("="*60)
    print("RASPBERRY PI HEADLESS TRACKER")
    print("="*60)
    
    # Detect runtime
    if args.runtime == 'auto':
        runtime = detect_runtime()
        if runtime is None:
            print("ERROR: No ML runtime found!")
            return
        print(f"✓ Runtime: {runtime.upper()}")
    else:
        runtime = args.runtime
    
    # Auto-detect model
    if args.model is None:
        args.model = 'models/brush_detector.tflite' if 'tflite' in runtime else 'models/brush_detector.onnx'
    
    if not Path(args.model).exists():
        print(f"ERROR: Model not found: {args.model}")
        return
    
    print(f"Model: {args.model}")
    print("="*60 + "\n")
    
    # Initialize tracker
    if runtime == 'onnx':
        from tracking.onnx_tracker import ONNXBrushTracker
        tracker = ONNXBrushTracker(
            model_path=args.model,
            confidence_threshold=args.conf_threshold,
            detection_interval=60,
        )
    else:
        from tracking.tflite_tracker import TFLiteBrushTracker
        tracker = TFLiteBrushTracker(
            model_path=args.model,
            confidence_threshold=args.conf_threshold,
            detection_interval=60,
        )
    
    # Initialize session
    session = BrushingSession(
        min_session_duration=args.duration,
        quadrant_target_duration=30,
    )
    
    # Open camera
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    
    if not cap.isOpened():
        print("ERROR: Camera not found")
        return
    
    print("✓ Camera ready\n")
    print("Press ENTER to start session...")
    input()
    
    session.start_session()
    print("\n✓ SESSION STARTED\n")
    
    last_print = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            bbox, confidence, method = tracker.process_frame(frame)
            status = session.update(frame, bbox)
            
            # Print every 2 seconds
            if status and time.time() - last_print >= 2.0:
                elapsed = int(status['elapsed'])
                progress = int(status['total_progress'] * 100)
                quadrant = status['current_quadrant'] or 'None'
                
                print(f"[{elapsed}s/{args.duration}s] {progress}% | Quadrant: {quadrant} | {method}")
                
                for quad in ['UL', 'UR', 'LL', 'LR']:
                    t = int(status['quadrant_times'][quad])
                    p = int(status['quadrant_progress'][quad] * 100)
                    mark = '✓' if p >= 100 else ' '
                    print(f"  {mark} {quad}: {t}s ({p}%)")
                print()
                
                last_print = time.time()
            
            if status and status['is_complete']:
                print("\n✓ SESSION COMPLETE!\n")
                break
            
            if status and status['elapsed'] >= args.duration:
                print("\n⏱ TIME EXPIRED\n")
                break
    
    except KeyboardInterrupt:
        print("\n\nInterrupted\n")
    
    summary = session.end_session()
    
    if summary:
        print("="*60)
        print("SUMMARY")
        print("="*60)
        print(f"Duration: {summary['duration']:.1f}s / {summary['duration_target']}s")
        print(f"Result: {'✓ PASS' if summary['overall_success'] else '✗ FAIL'}")
        print("\nQuadrants:")
        for quad, t in summary['quadrant_times'].items():
            mark = '✓' if t >= summary['quadrant_target'] else '✗'
            print(f"  {mark} {quad}: {t:.1f}s / {summary['quadrant_target']}s")
        print("="*60 + "\n")
        
        with open(args.save_results, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Saved: {args.save_results}")
    
    cap.release()


if __name__ == '__main__':
    main()