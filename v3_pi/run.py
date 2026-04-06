"""
v3 Pi entry point — CNN-only mode (no classical tracker).
MobileNetV3-Small 160x160 TFLite, runs CNN every frame with Kalman smoothing.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import cv2
import json
import time
import numpy as np

from tracking.pipeline import TrackingPipeline
from session.brushing_session import BrushingSession


class FramebufferDisplay:
    """Write frames directly to /dev/fb0 — no X11 needed."""

    def __init__(self, device="/dev/fb0"):
        self.device = device
        # Read framebuffer info from sysfs
        fb_name = Path(device).name  # e.g. "fb0"
        sysfs = Path(f"/sys/class/graphics/{fb_name}")
        # Parse resolution from virtual_size
        vsize = (sysfs / "virtual_size").read_text().strip().split(",")
        self.width, self.height = int(vsize[0]), int(vsize[1])
        # Parse bits per pixel
        self.bpp = int((sysfs / "bits_per_pixel").read_text().strip())
        self.bytes_per_pixel = self.bpp // 8
        self.stride = self.width * self.bytes_per_pixel
        print(f"Framebuffer: {self.width}x{self.height} @ {self.bpp}bpp")

    def show(self, frame):
        """Resize frame to fit screen and write to framebuffer."""
        h, w = frame.shape[:2]
        scale = min(self.width / w, self.height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h))

        # Create a black canvas at screen resolution
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Center the frame
        y_off = (self.height - new_h) // 2
        x_off = (self.width - new_w) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

        # Convert BGR to framebuffer pixel format
        if self.bytes_per_pixel == 4:
            # BGRA32
            bgra = cv2.cvtColor(canvas, cv2.COLOR_BGR2BGRA)
            raw = bgra.tobytes()
        elif self.bytes_per_pixel == 2:
            # RGB565
            r = (canvas[:, :, 2] >> 3).astype(np.uint16)
            g = (canvas[:, :, 1] >> 2).astype(np.uint16)
            b = (canvas[:, :, 0] >> 3).astype(np.uint16)
            rgb565 = (r << 11) | (g << 5) | b
            raw = rgb565.tobytes()
        else:
            raw = canvas.tobytes()

        with open(self.device, "wb") as fb:
            fb.write(raw)

    def clear(self):
        """Clear the framebuffer to black."""
        total = self.height * self.stride
        with open(self.device, "wb") as fb:
            fb.write(b"\x00" * total)


def main():
    p = argparse.ArgumentParser(description="Toothbrush v3 — Raspberry Pi")
    p.add_argument("--model", type=str, default="models/detector_v3_lowlight_160_float32.tflite",
                    help="Path to .tflite model")
    p.add_argument("--headless", action="store_true", help="No GUI, terminal output only")
    p.add_argument("--display", action="store_true", help="Show GUI via X11 (needs desktop)")
    p.add_argument("--framebuffer", action="store_true",
                    help="Show live video on HDMI via framebuffer (no desktop needed)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf_threshold", type=float, default=0.3)
    p.add_argument("--save_results", type=str, default=None)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--no_kalman", action="store_true", help="Disable Kalman filter")
    p.add_argument("--display_width", type=int, default=640)
    p.add_argument("--display_height", type=int, default=480)
    p.add_argument("--autostart", action="store_true",
                    help="Auto-start brushing session (no keypress needed)")
    args = p.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    pipeline = TrackingPipeline(
        str(model_path),
        img_size=160,
        confidence_threshold=args.conf_threshold,
        confirm_frames=1,
        drop_frames=5,
        ema_alpha=0.3,
        use_kalman=not args.no_kalman,
        grayscale=True,
        use_face_gate=True,
        face_detect_interval=15,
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
    window_name = "Toothbrush v3"

    fb = None
    if args.framebuffer:
        try:
            fb = FramebufferDisplay()
        except Exception as e:
            print(f"Framebuffer init failed: {e}")
            print("Try: sudo python3 run.py --framebuffer  (or add user to 'video' group)")
            return 1

    if args.display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_w, display_h)

    if args.autostart:
        session.start_session()
        session_started = True
        print("Session auto-started.")

    fps_ts = []
    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            bbox, conf, method = pipeline.process_frame(frame)

            if session_started:
                status = session.update(frame, bbox, face_box=pipeline._cached_face_box)
                if status and (args.display or args.framebuffer):
                    frame = session.visualize_status(frame, status)
                if status and status.get("is_complete"):
                    summary = session.end_session()
                    if args.save_results and summary:
                        with open(args.save_results, "w") as f:
                            json.dump(summary, f, indent=2)
                        print(f"\nResults saved to {args.save_results}")
                    session_started = False
            else:
                status = None

            # --- Build annotated frame for display/framebuffer ---
            if args.display or args.framebuffer:
                h, w = frame.shape[:2]
                scale = min(display_w / w, display_h / h, 2.0)
                show_w, show_h = int(w * scale), int(h * scale)
                display_frame = cv2.resize(frame, (show_w, show_h))

                now_ts = time.perf_counter()
                fps_ts.append(now_ts)
                fps_ts = [t for t in fps_ts if now_ts - t <= 1.0]
                fps = len(fps_ts)

                s = pipeline.stats
                sm = pipeline.state_machine
                lines = [
                    f"state: {sm.state}  method: {method}  conf: {conf:.2f}  smoothed: {sm.smoothed_conf:.2f}",
                    f"CNN: {s['cnn']}  kalman: {s['kalman_predictions']}  fail: {s['failures']}",
                    f"FPS: {fps}  transitions: {s['state_transitions']}",
                ]
                y0 = 24
                for i, line in enumerate(lines):
                    cv2.putText(display_frame, line, (8, y0 + i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
                    cv2.putText(display_frame, line, (8, y0 + i * 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                if bbox:
                    bx, by, bw, bh = bbox
                    sx, sy = int(bx * scale), int(by * scale)
                    sw, sh = int(bw * scale), int(bh * scale)
                    color = (0, 255, 0) if sm.is_tracking else (0, 255, 255)
                    cv2.rectangle(display_frame, (sx, sy), (sx + sw, sy + sh), color, 2)
                    label = f"{method} {conf:.2f}"
                    cv2.putText(display_frame, label, (sx, max(20, sy - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                if args.display:
                    cv2.imshow(window_name, display_frame)
                if args.framebuffer and fb:
                    fb.show(display_frame)

            # --- Headless terminal output ---
            if args.headless or args.framebuffer:
                frame_count += 1
                sm = pipeline.state_machine
                s = pipeline.stats
                inf_ms = pipeline.last_inference_ms
                tot_ms = pipeline.last_total_ms
                fps_now = 1000.0 / tot_ms if tot_ms > 0 else 0
                if session_started and status:
                    print(f"\r[{int(status['elapsed'])}s] quad={status.get('current_quadrant', '-')} "
                          f"conf={conf:.2f} state={sm.state} method={method} "
                          f"inf={inf_ms:.1f}ms tot={tot_ms:.1f}ms fps={fps_now:.0f} "
                          f"face={s['face_detected']}/{s['frames_processed']} ", end="", flush=True)
                elif frame_count % 10 == 0:
                    print(f"\rstate={sm.state} conf={conf:.2f} method={method} "
                          f"inf={inf_ms:.1f}ms tot={tot_ms:.1f}ms fps={fps_now:.0f} "
                          f"cnn={s['cnn']} face={s['face_detected']}/{s['frames_processed']} ", end="", flush=True)

            # --- Key handling (display mode only) ---
            if args.display:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    if not session_started:
                        session.start_session()
                        session_started = True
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
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cap.release()
        if args.display:
            cv2.destroyAllWindows()
        if fb:
            fb.clear()
        s = pipeline.stats
        total = s['frames_processed'] or 1
        print("\n--- v3 Pi Tracking Stats ---")
        print(f"  Frames processed:   {s['frames_processed']}")
        print(f"  CNN detections:     {s['cnn']} ({100*s['cnn']/total:.1f}%)")
        print(f"  Kalman predictions: {s['kalman_predictions']}")
        print(f"  Frame diff hints:   {s['frame_diff']}")
        print(f"  Failures:           {s['failures']}")
        print(f"  State transitions:  {s['state_transitions']}")
        print(f"  Face detected:      {s['face_detected']}/{total} ({100*s['face_detected']/total:.1f}%)")
        print(f"  Face missed:        {s['face_missed']}/{total} ({100*s['face_missed']/total:.1f}%)")
        print("----------------------------")
    return 0


if __name__ == "__main__":
    exit(main())
