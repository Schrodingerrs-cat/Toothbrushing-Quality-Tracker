"""
Single entry point: --model, --headless, --display, --runtime, --benchmark.
Works on laptop and Pi.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import cv2
import json
import time

from tracking.pipeline import TrackingPipeline
from session.brushing_session import BrushingSession


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="Path to .onnx or .tflite")
    p.add_argument("--headless", action="store_true", help="No GUI (Pi SSH)")
    p.add_argument("--display", action="store_true", help="Use display (Pi HDMI or laptop)")
    p.add_argument("--runtime", type=str, default=None, choices=["onnx", "tflite"], help="Force backend")
    p.add_argument("--benchmark", action="store_true", help="Only report FPS/accuracy, no session")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf_threshold", type=float, default=0.85)
    p.add_argument("--save_results", type=str, default=None)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--detection_interval", type=int, default=60)
    p.add_argument("--display_width", type=int, default=960, help="Display window width")
    p.add_argument("--display_height", type=int, default=720, help="Display window height")
    args = p.parse_args()
    if args.benchmark:
        from benchmark.benchmark_model import benchmark_onnx, benchmark_tflite
        import numpy as np
        # Minimal benchmark: need test dir - user can run benchmark/benchmark_model.py for full
        print("For full benchmark run: python benchmark/benchmark_model.py --test_images DIR --test_annotations DIR --models DIR")
        return 0
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1
    img_size = args.img_size
    if model_path.suffix.lower() == ".onnx":
        img_size = 224  # or 416 if ResNet
    pipeline = TrackingPipeline(
        str(model_path),
        img_size=img_size,
        confidence_threshold=args.conf_threshold,
        detection_interval=args.detection_interval,
    )
    session = BrushingSession(min_session_duration=args.duration)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    display_w, display_h = args.display_width, args.display_height
    session_started = False
    window_name = "Toothbrush v2"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_w, display_h)
    fps_ts = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            bbox, conf, method = pipeline.process_frame(frame)
            if session_started:
                status = session.update(frame, bbox)
                if status and not args.headless:
                    frame = session.visualize_status(frame, status)
                if status and status.get("is_complete"):
                    summary = session.end_session()
                    if args.save_results and summary:
                        with open(args.save_results, "w") as f:
                            json.dump(summary, f, indent=2)
                        print(f"Results saved to {args.save_results}")
                    session_started = False
            else:
                status = None
            if not args.headless:
                h, w = frame.shape[:2]
                scale = min(display_w / w, display_h / h, 2.0)
                show_w, show_h = int(w * scale), int(h * scale)
                display_frame = cv2.resize(frame, (show_w, show_h))
                # Stats overlay: method, confidence, CNN/ORB/frame_diff/failures, FPS
                now_ts = time.perf_counter()
                fps_ts.append(now_ts)
                fps_ts = [t for t in fps_ts if now_ts - t <= 1.0]
                fps = len(fps_ts) / 1.0 if fps_ts else 0
                s = pipeline.stats
                lines = [
                    f"method: {method}  conf: {conf:.2f}  (threshold {args.conf_threshold})",
                    f"CNN: {s['cnn']}  ORB: {s['orb']}  frame_diff: {s['frame_diff']}  failures: {s['failures']}",
                    f"FPS: {fps:.1f}  tracking: {pipeline.is_tracking}  interval: {args.detection_interval}",
                ]
                y0 = 24
                for i, line in enumerate(lines):
                    cv2.putText(display_frame, line, (8, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                    cv2.putText(display_frame, line, (8, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                if bbox:
                    x, y, w, h = bbox
                    sx, sy = int(x * scale), int(y * scale)
                    sw, sh = int(w * scale), int(h * scale)
                    cv2.rectangle(display_frame, (sx, sy), (sx + sw, sy + sh), (0, 255, 0), 2)
                    label = f"{method} {conf:.2f}"
                    cv2.putText(display_frame, label, (sx, max(20, sy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                frame = display_frame
            elif bbox and args.headless:
                x, y, w, h = bbox
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            if args.headless:
                if session_started and status:
                    print(f"\r[{int(status['elapsed'])}s] {status['current_quadrant'] or '-'} ", end="")
            else:
                cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if not session_started:
                    session.start_session()
                    session_started = True
                else:
                    summary = session.end_session()
                    if args.save_results and summary:
                        with open(args.save_results, "w") as f:
                            json.dump(summary, f, indent=2)
                    session_started = False
            if key == ord("r"):
                pipeline.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        s = pipeline.stats
        print("\n--- Tracking stats (on exit) ---")
        print(f"  CNN runs:      {s['cnn']}")
        print(f"  ORB updates:   {s['orb']}")
        print(f"  frame_diff:    {s['frame_diff']}")
        print(f"  failures:      {s['failures']}")
        print("--------------------------------")
    return 0


if __name__ == "__main__":
    exit(main())
