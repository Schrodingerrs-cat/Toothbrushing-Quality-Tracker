"""
v3 entry point. Adds tracker selection, adaptive intervals, state machine display.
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
    p.add_argument("--video", type=str, default=None, help="Path to video file (overrides --camera)")
    p.add_argument("--conf_threshold", type=float, default=0.3)
    p.add_argument("--save_debug_frames", type=str, default=None,
                    help="Directory to save frames where CNN fails to detect (for debugging)")
    p.add_argument("--save_results", type=str, default=None)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--img_size", type=int, default=160)
    p.add_argument("--no_grayscale", action="store_true", help="Disable grayscale preprocessing (default: grayscale ON)")
    p.add_argument("--detection_interval", type=int, default=60)
    p.add_argument("--display_width", type=int, default=960, help="Display window width")
    p.add_argument("--display_height", type=int, default=720, help="Display window height")
    # v3 options
    p.add_argument("--tracker", type=str, default="none", choices=["none", "optflow", "orb", "mosse", "kcf"],
                    help="Tracker backend (default: none = CNN every frame + Kalman)")
    p.add_argument("--no_kalman", action="store_true", help="Disable Kalman filter")
    p.add_argument("--confirm_frames", type=int, default=1,
                    help="Consecutive detections to confirm tracking")
    p.add_argument("--drop_frames", type=int, default=5,
                    help="Consecutive failures to drop tracking")
    p.add_argument("--ema_alpha", type=float, default=0.3,
                    help="EMA smoothing factor for confidence")
    p.add_argument("--interval_stable", type=int, default=15)
    p.add_argument("--interval_normal", type=int, default=10)
    p.add_argument("--interval_unstable", type=int, default=5)
    args = p.parse_args()

    if args.benchmark:
        print("For full benchmark run: python benchmark/benchmark_model.py --test_images DIR --test_annotations DIR --models DIR")
        return 0

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    img_size = args.img_size

    pipeline = TrackingPipeline(
        str(model_path),
        img_size=img_size,
        confidence_threshold=args.conf_threshold,
        detection_interval=args.detection_interval,
        tracker_type=args.tracker,
        interval_stable=args.interval_stable,
        interval_normal=args.interval_normal,
        interval_unstable=args.interval_unstable,
        confirm_frames=args.confirm_frames,
        drop_frames=args.drop_frames,
        ema_alpha=args.ema_alpha,
        use_kalman=not args.no_kalman,
        grayscale=not args.no_grayscale,
    )

    session = BrushingSession(min_session_duration=args.duration)
    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open {'video: ' + args.video if args.video else 'camera'}")
        return 1
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    display_w, display_h = args.display_width, args.display_height
    session_started = False
    window_name = "Toothbrush v3"

    # Debug frame saving setup
    debug_dir = None
    debug_frame_count = 0
    if args.save_debug_frames:
        import os
        debug_dir = args.save_debug_frames
        os.makedirs(debug_dir, exist_ok=True)
        print(f"Saving missed-detection frames to {debug_dir}/")

    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_w, display_h)

    fps_ts = []
    frame_num = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1

            bbox, conf, method = pipeline.process_frame(frame)

            # Save frames where CNN found nothing (for debugging model gaps)
            if debug_dir is not None and bbox is None:
                debug_frame_count += 1
                cv2.imwrite(f"{debug_dir}/miss_{frame_num:05d}.jpg", frame)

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

                now_ts = time.perf_counter()
                fps_ts.append(now_ts)
                fps_ts = [t for t in fps_ts if now_ts - t <= 1.0]
                fps = len(fps_ts) / 1.0 if fps_ts else 0

                s = pipeline.stats
                sm = pipeline.state_machine
                lines = [
                    f"state: {sm.state}  method: {method}  conf: {conf:.2f}  smoothed: {sm.smoothed_conf:.2f}",
                    f"CNN: {s['cnn']}  {args.tracker}: {s['tracker']}  "
                    f"kalman: {s['kalman_predictions']}  diff: {s['frame_diff']}  fail: {s['failures']}",
                    f"FPS: {fps:.1f}  interval: {pipeline.detection_interval}  transitions: {s['state_transitions']}",
                ]
                y0 = 24
                for i, line in enumerate(lines):
                    cv2.putText(display_frame, line, (8, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
                    cv2.putText(display_frame, line, (8, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                if bbox:
                    x, y, w, h = bbox
                    sx, sy = int(x * scale), int(y * scale)
                    sw, sh = int(w * scale), int(h * scale)
                    # Color by state: green=tracking, yellow=searching
                    color = (0, 255, 0) if sm.is_tracking else (0, 255, 255)
                    cv2.rectangle(display_frame, (sx, sy), (sx + sw, sy + sh), color, 2)
                    label = f"{method} {conf:.2f}"
                    cv2.putText(display_frame, label, (sx, max(20, sy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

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
                    # Reset pipeline stats for new session
                    for k in pipeline.stats:
                        pipeline.stats[k] = 0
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
        print("\n--- v3 Tracking Stats ---")
        print(f"  CNN detections:     {s['cnn']}")
        print(f"  Tracker updates:    {s['tracker']}")
        print(f"  Kalman predictions: {s['kalman_predictions']}")
        print(f"  Frame diff hints:   {s['frame_diff']}")
        print(f"  Failures:           {s['failures']}")
        print(f"  State transitions:  {s['state_transitions']}")
        print(f"  Rejected (sanity):  {s['rejected_sanity']}")
        print(f"  Rejected (jump):    {s['rejected_jump']}")
        print("-------------------------")
        if debug_dir is not None:
            print(f"  Debug frames saved: {debug_frame_count} to {debug_dir}/")
    return 0


if __name__ == "__main__":
    exit(main())
