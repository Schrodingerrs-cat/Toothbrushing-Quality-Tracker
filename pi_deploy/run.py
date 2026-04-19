#!/usr/bin/env python3
"""
Toothbrush detection + hand gesture tracking — Raspberry Pi Zero 2W deployment.

Flow:
  1. CNN detects toothbrush (runs every frame while SCANNING)
  2. Once brush found → fire hand gesture pipeline (palm detection + landmarks)
  3. Track brushing quality: zone, motion, grip, session timer
  4. If brush lost → stop hand pipeline, back to CNN-only SCANNING

Optimizations for Pi Zero 2W:
  - CNN-first gating: hand pipeline only runs when brush detected (saves compute)
  - Palm detection runs every N frames (reuses cached bbox between)
  - Single hand tracking only (primary hand holding brush)
  - onnxruntime with reduced thread count
  - Lower camera resolution (320x240 default)
  - Framebuffer display (no X11/desktop needed)
"""

import csv
import copy
import argparse
import itertools
import sys
import time
from pathlib import Path
from math import degrees
from collections import Counter, deque

import cv2 as cv
import numpy as np

from utils.cvfpscalc import CvFpsCalc
from utils.utils import rotate_and_crop_rectangle
from model.palm_detection import PalmDetection
from model.hand_landmark import HandLandmark
from model.keypoint_classifier import KeyPointClassifier
from model.point_history_classifier import PointHistoryClassifier
from utils.toothbrush_tracking import (
    BrushingMotionClassifier,
    BrushPositionEstimator,
    GripClassifier,
    HandMotionTracker,
    classify_tooth_zone,
    palm_facing,
)
from utils.brushing_session import BrushingSession, IDLE_TIMEOUT_S, CANONICAL_ZONES
from utils.hud import compose_pi_frame, make_report_image
from utils.perf import StageTimer, FrameGrabber
from tracking.pipeline import TrackingPipeline
from display import FramebufferDisplay


_DEFAULT_TOOTHBRUSH_MODEL = Path(__file__).parent / "models" / "detector_v3_lowlight_160.onnx"


def get_args():
    parser = argparse.ArgumentParser(description="Toothbrush tracker — RPi Zero 2W")
    parser.add_argument('-d',  '--device',          type=int,   default=0)
    parser.add_argument('-wi', '--width',            type=int,   default=320)
    parser.add_argument('-he', '--height',           type=int,   default=240)
    parser.add_argument('-mdc','--min_detection_confidence', type=float, default=0.6)
    parser.add_argument('--disable_image_flip', action='store_true')
    # Toothbrush CNN
    parser.add_argument('--toothbrush-model', type=str, default=str(_DEFAULT_TOOTHBRUSH_MODEL))
    parser.add_argument('--toothbrush-conf', type=float, default=0.3)
    parser.add_argument('--toothbrush-img-size', type=int, default=160)
    parser.add_argument('--toothbrush-color', action='store_true')
    parser.add_argument('--tracker', type=str, default='none',
                        choices=['none', 'optflow', 'orb', 'mosse', 'kcf'])
    parser.add_argument('--no-kalman', action='store_true')
    # Brush gate
    parser.add_argument('--recheck-interval', type=int, default=90)
    parser.add_argument('--recheck-miss-limit', type=int, default=3)
    # Palm detection frequency (skip N-1 out of N frames)
    parser.add_argument('--palm-every-n', type=int, default=5,
                        help='Run palm detection every N frames (reuse bbox between). Default 5.')
    # Motion
    parser.add_argument('--hand-speed-thresh', type=float, default=1.5)
    # Brush geometry (overlay accuracy)
    parser.add_argument('--brush-head-extend', type=float, default=1.5,
                        help='Brush head extension past index MCP, in knuckle-line units. '
                             'Raise to draw a longer brush (default 1.5).')
    parser.add_argument('--brush-handle-extend', type=float, default=0.8,
                        help='Brush handle extension past pinky MCP, in knuckle-line units '
                             '(default 0.8).')
    # Display
    parser.add_argument('--framebuffer', action='store_true',
                        help='Use /dev/fb0 framebuffer (no X11 needed)')
    parser.add_argument('--headless', action='store_true',
                        help='No display at all (terminal output only)')
    parser.add_argument('--display', action='store_true',
                        help='Use X11 cv2.imshow (needs desktop)')
    # ONNX threads
    parser.add_argument('--threads', type=int, default=4,
                        help='ONNX intra-op threads (default 4 = all Pi Zero cores)')
    # Optional quantized model overrides (keep originals on disk; opt-in via flag)
    parser.add_argument('--palm-model', type=str, default=None,
                        help='Override palm detection ONNX path (e.g. *_int8.onnx).')
    parser.add_argument('--landmark-model', type=str, default=None,
                        help='Override hand landmark ONNX path (e.g. *_int8.onnx).')
    parser.add_argument('--keypoint-model', type=str, default=None,
                        help='Override keypoint classifier ONNX path.')
    parser.add_argument('--pointhist-model', type=str, default=None,
                        help='Override point-history classifier ONNX path.')
    # Instrumentation / threading
    parser.add_argument('--metrics-interval', type=float, default=2.0,
                        help='Seconds between [perf] log lines. 0 disables.')
    parser.add_argument('--no-grabber', action='store_true',
                        help='Disable threaded frame grabber (synchronous cap.read). '
                             'Use for A/B comparison against threaded capture.')
    parser.add_argument('--display-every-n', type=int, default=1,
                        help='Update the framebuffer every N frames. Increase to '
                             'trade UI smoothness for higher pipeline FPS.')
    parser.add_argument('--debug-zone', action='store_true',
                        help='Print per-frame zone-signal traces (span_ratio, '
                             'y-deltas, wrist/thumb/pinky-tip y) to characterise '
                             'the right-side upper/lower rule.')
    return parser.parse_args()


def draw_brush_overlay(image, brush_info):
    head = tuple(brush_info["head_pt"].astype(int))
    tail = tuple(brush_info["tail_pt"].astype(int))
    knuckles = brush_info["knuckle_pts"].astype(int)
    angle = brush_info["angle_deg"]
    for pt in knuckles:
        cv.circle(image, tuple(pt), 3, (0, 255, 200), -1, cv.LINE_AA)
    cv.line(image, tail, head, (180, 80, 255), 3, cv.LINE_AA)
    axis = brush_info["axis_vec"]
    perp = np.array([-axis[1], axis[0]])
    head_f = brush_info["head_pt"]
    head_len, head_w = 14.0, 6.0
    tip = head_f + axis * head_len
    corners = np.array([
        head_f + perp * head_w, head_f - perp * head_w,
        tip - perp * head_w, tip + perp * head_w,
    ], dtype=np.int32)
    cv.fillPoly(image, [corners], (255, 120, 200), cv.LINE_AA)
    mid = ((head[0] + tail[0]) // 2, (head[1] + tail[1]) // 2 - 10)
    cv.putText(image, f'{angle:.0f}', mid,
               cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 255), 1, cv.LINE_AA)
    return image


def main():
    args = get_args()

    # Set ONNX thread count globally before loading models
    import onnxruntime
    onnxruntime.set_default_logger_severity(3)

    onnx_providers = ['CPUExecutionProvider']
    onnx_sess_opts = onnxruntime.SessionOptions()
    onnx_sess_opts.intra_op_num_threads = args.threads
    onnx_sess_opts.inter_op_num_threads = 1
    onnx_sess_opts.log_severity_level = 3

    cap_width = args.width
    cap_height = args.height
    min_detection_confidence = args.min_detection_confidence

    lines_hand = [
        [0,1],[1,2],[2,3],[3,4],
        [0,5],[5,6],[6,7],[7,8],
        [5,9],[9,10],[10,11],[11,12],
        [9,13],[13,14],[14,15],[15,16],
        [13,17],[17,18],[18,19],[19,20],[0,17],
    ]

    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)
    # Reduce camera buffer to 1 frame (lower latency)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)

    # Threaded capture (producer-consumer, drops stale frames)
    grabber = None if args.no_grabber else FrameGrabber(cap).start()
    stage_timer = StageTimer(alpha=0.2)
    last_log_t = time.monotonic()
    disp_frame_counter = 0

    # Display setup
    fb_display = None
    use_cv_display = False
    if args.framebuffer:
        try:
            fb_display = FramebufferDisplay()
        except Exception as e:
            print(f"[display] framebuffer failed: {e}, falling back to headless")
    elif args.display:
        use_cv_display = True
    elif not args.headless:
        # Default: try framebuffer, fall back to headless
        try:
            fb_display = FramebufferDisplay()
        except Exception:
            print("[display] no framebuffer, running headless")

    # Load models
    print("[init] loading hand models...")
    palm_kw = {"model_path": args.palm_model} if args.palm_model else {}
    lm_kw = {"model_path": args.landmark_model} if args.landmark_model else {}
    kp_kw = {"model_path": args.keypoint_model} if args.keypoint_model else {}
    ph_kw = {"model_path": args.pointhist_model} if args.pointhist_model else {}
    for label, kw in (("palm", palm_kw), ("landmark", lm_kw),
                      ("keypoint", kp_kw), ("pointhist", ph_kw)):
        if kw:
            print(f"[init] {label} model override: {kw['model_path']}")
    palm_detection = PalmDetection(
        score_threshold=min_detection_confidence,
        providers=onnx_providers,
        **palm_kw,
    )
    hand_landmark = HandLandmark(providers=onnx_providers, **lm_kw)
    keypoint_classifier = KeyPointClassifier(providers=onnx_providers, **kp_kw)
    point_history_classifier = PointHistoryClassifier(providers=onnx_providers, **ph_kw)

    with open('model/keypoint_classifier/keypoint_classifier_label.csv',
              encoding='utf-8-sig') as f:
        keypoint_classifier_labels = [row[0] for row in csv.reader(f)]
    with open('model/point_history_classifier/point_history_classifier_label.csv',
              encoding='utf-8-sig') as f:
        point_history_classifier_labels = [row[0] for row in csv.reader(f)]

    cvFpsCalc = CvFpsCalc(buffer_len=10)

    history_length = 16
    point_history = {}
    pre_point_history = {}
    gesture_history_length = 10
    finger_gesture_history = {}

    # Per-hand tracking state
    motion_classifiers = {}
    zone_histories = {}
    brush_estimators = {}
    hand_motion_trackers = {}
    grip_classifiers = {}
    # Rolling windows for majority-smoothing raw per-frame labels.
    zone_smooth_window = 15
    palm_histories = {}
    palm_smooth_window = 9
    # Minimum normalised |cross| to trust a palm/back reading.
    # Below this the hand is roughly edge-on and the sign flips randomly.
    palm_score_gate = 0.15

    # --- v3 tracking pipeline ---
    tb_pipeline = None
    tb_raw = (args.toothbrush_model or "").strip()
    if tb_raw.lower() in ("none", "off"):
        tb_raw = ""
    tb_path = Path(tb_raw).expanduser() if tb_raw else None
    if tb_path and not tb_path.is_absolute():
        tb_path = (Path.cwd() / tb_path).resolve()
    if tb_path and tb_path.is_file():
        try:
            tb_pipeline = TrackingPipeline(
                str(tb_path),
                img_size=args.toothbrush_img_size,
                confidence_threshold=args.toothbrush_conf,
                tracker_type=args.tracker,
                use_kalman=not args.no_kalman,
                grayscale=not args.toothbrush_color,
                interval_stable=15,
                interval_normal=10,
                interval_unstable=5,
                confirm_frames=1,
                drop_frames=5,
                ema_alpha=0.3,
            )
            print(f"[toothbrush CNN] loaded {tb_path}")
        except Exception as e:
            print(f"[toothbrush CNN] disabled: {e}")
            tb_pipeline = None
    elif tb_raw:
        print(f"[toothbrush CNN] file not found: {tb_path}")

    # Session
    session = BrushingSession(log_dir="logs")
    last_hand_time = time.monotonic()
    session_ended = False
    report_image = None

    palm_trackid_cxcy = {}
    wh_ratio = cap_width / cap_height
    image = None

    # Brush gate state machine
    brush_gate_state = "SCANNING"
    recheck_counter = 0
    recheck_miss_streak = 0
    last_confirmed_bbox = None

    # Palm detection frame skipping
    palm_frame_counter = 0
    cached_hands = []
    cached_rects = np.empty((0, 5), dtype=np.float32)
    cached_not_rotate_rects = []
    # Landmark cache — skip re-running lm on identical cached palm crops.
    # When palm is fresh, lm runs and its output is stored here; while palm is
    # cached, lm is also reused (the input crop would be identical anyway).
    cached_landmarks = None  # list[np.ndarray] or None
    cached_lm_meta = None    # rotated_image_size_leftrights
    cached_lm_rects = None   # rects array at the moment lm last ran

    print(f"[init] ready — camera {cap_width}x{cap_height}")
    print(f"[init] palm detection every {args.palm_every_n} frames")
    if fb_display:
        print("[init] using framebuffer display")
    elif use_cv_display:
        print("[init] using X11 display")
    else:
        print("[init] headless mode")

    # Signal handling — clean SIGINT/SIGTERM shutdown so framebuffer gets cleared
    import signal as _signal
    _stop_flag = {"v": False}
    def _on_signal(signum, frame):
        _stop_flag["v"] = True
    _signal.signal(_signal.SIGINT, _on_signal)
    _signal.signal(_signal.SIGTERM, _on_signal)

    while True:
        if _stop_flag["v"]:
            break
        fps = cvFpsCalc.get()
        tb_bbox = None
        tb_conf = 0.0
        tb_method = "none"
        brush_ok = False
        cur_grip_conf = 0.0
        cur_motion = "—"

        if use_cv_display:
            key = cv.waitKey(1)
            if key == 27:
                if not session_ended:
                    report = session.end()
                    report_image = make_report_image(report)
                    session_ended = True
                break

        with stage_timer.time("cap"):
            if grabber is not None:
                ret, image = grabber.read(timeout=2.0)
            else:
                ret, image = cap.read()
        if not ret or image is None:
            print("[cap] no frame — exiting")
            break
        image = image if args.disable_image_flip else cv.flip(image, 1)
        debug_image = copy.deepcopy(image)

        # ========================================= CNN Brush Detection (runs FIRST)
        if tb_pipeline is not None:
            if brush_gate_state == "SCANNING":
                with stage_timer.time("cnn"):
                    tb_bbox, tb_conf, tb_method = tb_pipeline.process_frame(image)
                if tb_bbox is not None and tb_pipeline.is_tracking:
                    brush_gate_state = "TRACKING"
                    recheck_counter = 0
                    recheck_miss_streak = 0
                    last_confirmed_bbox = tb_bbox
                    brush_ok = True
                    print(f"[brush-gate] SCANNING -> TRACKING (conf={tb_conf:.2f})")
            elif brush_gate_state == "TRACKING":
                brush_ok = True
                recheck_counter += 1
                if recheck_counter >= args.recheck_interval:
                    recheck_counter = 0
                    with stage_timer.time("cnn"):
                        tb_bbox, tb_conf, tb_method = tb_pipeline.process_frame(image)
                    if tb_bbox is not None:
                        recheck_miss_streak = 0
                        last_confirmed_bbox = tb_bbox
                    else:
                        recheck_miss_streak += 1
                    if recheck_miss_streak >= args.recheck_miss_limit:
                        brush_gate_state = "SCANNING"
                        brush_ok = False
                        last_confirmed_bbox = None
                        print("[brush-gate] TRACKING -> SCANNING (brush lost)")
                else:
                    tb_bbox = last_confirmed_bbox
                    tb_conf = 0.0
                    tb_method = "cached"
        else:
            brush_ok = True

        # ========================================= Palm Detection (only when brush OK)
        hands = []
        rects = []
        not_rotate_rects = []
        cropted_rotated_hands_images = []
        palm_trackid_box_x1y1s = {}

        if brush_ok:
            palm_frame_counter += 1
            run_palm = (palm_frame_counter % args.palm_every_n == 1) or (palm_frame_counter <= 1)

            if run_palm:
                with stage_timer.time("palm"):
                    hands = palm_detection(image)
                cached_hands = hands
                # New palm bbox → invalidate landmark cache so lm runs fresh below
                cached_landmarks = None
                cached_lm_meta = None
                cached_lm_rects = None
            else:
                hands = cached_hands
        else:
            palm_frame_counter = 0
            cached_hands = []
            cached_landmarks = None
            cached_lm_meta = None
            cached_lm_rects = None

        hand_detected_this_frame = len(hands) > 0

        if not hand_detected_this_frame:
            palm_trackid_cxcy = {}
            motion_classifiers.clear()
            zone_histories.clear()
            brush_estimators.clear()
            hand_motion_trackers.clear()
            grip_classifiers.clear()
            palm_histories.clear()
            idle_s = time.monotonic() - last_hand_time
            if idle_s >= IDLE_TIMEOUT_S and not session_ended:
                report = session.end()
                report_image = make_report_image(report)
                session_ended = True
            if not session_ended:
                session.keepalive()
        else:
            last_hand_time = time.monotonic()
            if session_ended:
                session = BrushingSession(log_dir="logs")
                session_ended = False
                report_image = None

        if len(hands) > 0:
            # Only process first hand (single hand mode for Pi)
            hand = hands[0]
            sqn_rr_size = hand[0]
            rotation = hand[1]
            sqn_rr_center_x = hand[2]
            sqn_rr_center_y = hand[3]

            cx = int(sqn_rr_center_x * cap_width)
            cy = int(sqn_rr_center_y * cap_height)
            xmin = int((sqn_rr_center_x - (sqn_rr_size / 2)) * cap_width)
            xmax = int((sqn_rr_center_x + (sqn_rr_size / 2)) * cap_width)
            ymin = int((sqn_rr_center_y - (sqn_rr_size * wh_ratio / 2)) * cap_height)
            ymax = int((sqn_rr_center_y + (sqn_rr_size * wh_ratio / 2)) * cap_height)
            xmin = max(0, xmin); xmax = min(cap_width, xmax)
            ymin = max(0, ymin); ymax = min(cap_height, ymax)
            degree = degrees(rotation)
            rects = np.asarray([[cx, cy, (xmax-xmin), (ymax-ymin), degree]], dtype=np.float32)

            cropted_rotated_hands_images = rotate_and_crop_rectangle(
                image=image, rects_tmp=rects,
                operation_when_cropping_out_of_range='padding',
            )

            x1 = cx - int(rects[0][2] // 2)
            y1 = cy - int(rects[0][3] // 2)
            x2 = cx + int(rects[0][2] // 2)
            y2 = cy + int(rects[0][3] // 2)
            not_rotate_rects = [[cx, cy, x1, y1, x2, y2, 0]]

            # Draw hand bbox
            rects_tuple = ((rects[0][0], rects[0][1]), (rects[0][2], rects[0][3]), rects[0][4])
            box = cv.boxPoints(rects_tuple).astype(np.intp)
            cv.drawContours(debug_image, [box], 0, (0,0,255), 2, cv.LINE_AA)
            cv.rectangle(debug_image, (x1, y1), (x2, y2), (0,128,255), 1, cv.LINE_AA)

            trackid = 1
            palm_trackid_cxcy = {trackid: [cx, cy]}
            palm_trackid_box_x1y1s = {trackid: [x1, y1]}

        # ========================================= Hand Landmark
        if len(cropted_rotated_hands_images) > 0:
            if cached_landmarks is not None and cached_lm_meta is not None:
                # Reuse — palm bbox hasn't changed since lm last ran, so crop is
                # identical and lm would produce the same output.
                hand_landmarks = cached_landmarks
                rotated_image_size_leftrights = cached_lm_meta
            else:
                with stage_timer.time("lm"):
                    hand_landmarks, rotated_image_size_leftrights = hand_landmark(
                        images=cropted_rotated_hands_images, rects=rects,
                    )
                cached_landmarks = hand_landmarks
                cached_lm_meta = rotated_image_size_leftrights
                cached_lm_rects = rects

            if len(hand_landmarks) > 0:
                pre_processed_landmarks = []
                trackid = 1
                landmark = hand_landmarks[0]
                rotated_image_size_leftright = rotated_image_size_leftrights[0]
                not_rotate_rect = not_rotate_rects[0]
                x1y1 = palm_trackid_box_x1y1s[trackid]

                x1, y1 = x1y1
                rotated_image_width, _, left_hand_0_or_right_hand_1 = rotated_image_size_leftright
                thick_coef = rotated_image_width / 400
                lines = np.asarray([
                    np.array([landmark[point] for point in line]).astype(np.int32)
                    for line in lines_hand
                ])
                radius = int(1 + thick_coef * 5)
                cv.polylines(debug_image, lines, False, (255,0,0), max(1, int(radius)), cv.LINE_AA)

                left_hand_0_or_right_hand_1 = (
                    left_hand_0_or_right_hand_1 if args.disable_image_flip
                    else (1 - left_hand_0_or_right_hand_1)
                )
                handedness = 'L' if left_hand_0_or_right_hand_1 == 0 else 'R'
                _, _, x1d, y1d, _, _, _ = not_rotate_rect
                text_x = max(min(x1d, cap_width-100), 5)
                text_y = max(min(y1d-10, cap_height-20), 30)
                cv.putText(debug_image, f'{handedness}',
                           (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                           (59,255,255), 1, cv.LINE_AA)

                # Grip detection
                lm_float = np.asarray(landmark, dtype=np.float64)
                gc = grip_classifiers.setdefault(trackid, GripClassifier())
                is_gripping, grip_conf = gc.update(lm_float)
                cur_grip_conf = grip_conf

                # Toothbrush tracking
                mc = motion_classifiers.setdefault(trackid, BrushingMotionClassifier(window=20))
                zh = zone_histories.setdefault(
                    trackid, deque(maxlen=zone_smooth_window)
                )
                mc.update(lm_float)
                motion_label = mc.classify()
                cur_motion = motion_label
                raw_zone = classify_tooth_zone(lm_float)
                zh.append((raw_zone[0], raw_zone[1]))
                jaw_side, _ = Counter(zh).most_common(1)[0]
                smoothed_zone = (jaw_side[0], jaw_side[1], "outer")
                zone_str = f'{smoothed_zone[0]} {smoothed_zone[1]}'

                # Palm vs back-of-hand → brush side (palm=LEFT, back=RIGHT).
                # Only append confident readings so edge-on frames don't
                # pollute the majority vote.
                palm_label, palm_score = palm_facing(lm_float, handedness)
                ph = palm_histories.setdefault(
                    trackid, deque(maxlen=palm_smooth_window)
                )
                if palm_score >= palm_score_gate:
                    ph.append(palm_label)
                if ph:
                    smoothed_palm, _ = Counter(ph).most_common(1)[0]
                    brush_side = 'L' if smoothed_palm == 'palm' else 'R'
                else:
                    smoothed_palm = '?'
                    brush_side = '?'

                if args.debug_zone:
                    lm2d = lm_float[:, :2]
                    hand_len = float(np.linalg.norm(lm2d[9] - lm2d[0]))
                    span_ratio = (float(np.linalg.norm(lm2d[6] - lm2d[18])) / hand_len
                                  if hand_len > 1e-3 else 0.0)
                    y6_18 = float(lm2d[18, 1] - lm2d[6, 1])
                    y5_17 = float(lm2d[17, 1] - lm2d[5, 1])
                    print(
                        f"[zone] raw={raw_zone[0][:3]}/{raw_zone[1][:3]} "
                        f"span={span_ratio:.2f} y6_18={y6_18:+.0f} y5_17={y5_17:+.0f} "
                        f"wrist_y={float(lm2d[0,1]):.0f} thumb_y={float(lm2d[4,1]):.0f} "
                        f"ptip_y={float(lm2d[20,1]):.0f}",
                        flush=True,
                    )

                tb_y = text_y + 16
                grip_color = (0, 220, 100) if is_gripping else (0, 100, 220)
                cv.putText(debug_image, f'G:{grip_conf:.1f}',
                           (text_x, tb_y), cv.FONT_HERSHEY_SIMPLEX, 0.4,
                           grip_color, 1, cv.LINE_AA)

                if brush_ok:
                    cv.putText(debug_image, f'{motion_label}',
                               (text_x, tb_y+14), cv.FONT_HERSHEY_SIMPLEX, 0.35,
                               (0,200,255), 1, cv.LINE_AA)
                    cv.putText(debug_image, f'{zone_str}',
                               (text_x, tb_y+28), cv.FONT_HERSHEY_SIMPLEX, 0.35,
                               (0,200,255), 1, cv.LINE_AA)
                    side_color = ((120, 220, 80) if brush_side == 'L'
                                  else (80, 180, 255) if brush_side == 'R'
                                  else (160, 160, 160))
                    cv.putText(debug_image,
                               f'brush:{brush_side} ({smoothed_palm})',
                               (text_x, tb_y+42), cv.FONT_HERSHEY_SIMPLEX, 0.35,
                               side_color, 1, cv.LINE_AA)

                # Brush position estimation
                bpe = brush_estimators.setdefault(
                    trackid,
                    BrushPositionEstimator(
                        head_extend=args.brush_head_extend,
                        handle_extend=args.brush_handle_extend,
                    ),
                )
                brush = bpe.update(lm_float)
                if brush_ok:
                    debug_image = draw_brush_overlay(debug_image, brush)

                # Session update
                hmt = hand_motion_trackers.setdefault(trackid, HandMotionTracker(window=12))
                hmt.update(lm_float)
                hand_speed = hmt.mean_speed()
                timer_active = True
                pause_reason = ""
                if not brush_ok:
                    timer_active = False
                    pause_reason = "No brush"
                elif hand_speed < args.hand_speed_thresh:
                    timer_active = False
                    pause_reason = "Hand still"
                session.update(
                    zone=smoothed_zone,
                    motion=motion_label,
                    timer_active=timer_active,
                    pause_reason=pause_reason,
                )

                # Keypoint classification
                pre_processed_landmark = pre_process_landmark(landmark)
                pre_processed_landmarks.append(pre_processed_landmark)

                with stage_timer.time("cls"):
                    hand_sign_ids = keypoint_classifier(
                        np.asarray(pre_processed_landmarks, dtype=np.float32)
                    )
                hand_sign_id = hand_sign_ids[0]
                point_history.setdefault(trackid, deque(maxlen=history_length))
                if hand_sign_id == 2:
                    point_history[trackid].append(list(landmark[8]))
                else:
                    point_history[trackid].append([0, 0])

            else:
                point_history = {}
                motion_classifiers.clear()
                zone_histories.clear()
                brush_estimators.clear()
                hand_motion_trackers.clear()
                grip_classifiers.clear()
                if not session_ended:
                    session.keepalive()
        else:
            point_history = {}

        # --- Brush gate banner ---
        if tb_pipeline is not None and brush_gate_state == "SCANNING":
            cv.putText(debug_image, "SCANNING...",
                       (cap_width // 2 - 50, cap_height - 8),
                       cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 240), 1, cv.LINE_AA)

        # --- Brush CNN box ---
        if tb_bbox is not None and tb_pipeline is not None:
            bx, by, bw, bh = tb_bbox
            box_color = (60, 220, 120) if brush_ok else (0, 200, 240)
            cv.rectangle(debug_image, (bx, by), (bx + bw, by + bh),
                         box_color, 2, cv.LINE_AA)
            if tb_conf > 0:
                cv.putText(debug_image, f'{tb_conf:.2f}',
                           (bx, max(12, by - 3)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.35, box_color, 1, cv.LINE_AA)

        # --- Composed output frame (camera + sidebar, single image) ---
        hud_state = session.get_hud()
        grabber_stats = grabber.stats() if grabber is not None else (0, 0, 0)
        composed = compose_pi_frame(
            camera_img=debug_image,
            hud=hud_state,
            stage_ema_ms=stage_timer.ema_ms(),
            fps=fps,
            gate_state=brush_gate_state,
            grabber_stats=grabber_stats,
            brush_ok=brush_ok,
            grip_conf=cur_grip_conf,
        )

        disp_frame_counter += 1
        if args.display_every_n <= 1 or disp_frame_counter % args.display_every_n == 0:
            with stage_timer.time("disp"):
                if fb_display:
                    fb_display.show(composed)
                elif use_cv_display:
                    cv.imshow('Toothbrush Tracker', composed)

        # --- Metrics log line (every metrics-interval seconds) ---
        now = time.monotonic()
        if args.metrics_interval > 0 and (now - last_log_t) >= args.metrics_interval:
            last_log_t = now
            ema = stage_timer.ema_ms()
            mc_total = max(sum(hud_state.motion_counts.values()), 1)
            dom_motion, dom_count = (max(hud_state.motion_counts.items(), key=lambda kv: kv[1])
                                      if hud_state.motion_counts else ("—", 0))
            scrub_pct = hud_state.motion_counts.get("horizontal_scrub", 0) / mc_total * 100
            zone_parts = []
            labels = {("upper", "left_molars"): "UL", ("upper", "right_molars"): "UR",
                      ("lower", "left_molars"): "LL", ("lower", "right_molars"): "LR"}
            for jaw, side in CANONICAL_ZONES:
                zone_parts.append(f"{labels[(jaw, side)]}:{hud_state.zone_time.get((jaw, side), 0.0):.0f}")
            stage_parts = " ".join(f"{k}={ema[k]:.1f}" for k in ("cap", "cnn", "palm", "lm", "cls", "disp") if k in ema)
            prod, drop, fails = grabber_stats
            drop_pct = (drop / prod * 100.0) if prod > 0 else 0.0
            disp_drops = fb_display.drops() if fb_display is not None else 0
            print(
                f"[perf] t={hud_state.elapsed_s:5.1f}s fps={fps:4.1f} "
                f"state={brush_gate_state} brush={'ok' if brush_ok else 'no'} "
                f"grip={cur_grip_conf:.2f} motion={dom_motion}({dom_count/mc_total*100:.0f}%) "
                f"scrub={scrub_pct:.0f}% | stage {stage_parts} ms | "
                f"cap prod={prod} drop={drop}({drop_pct:.0f}%) fail={fails} | "
                f"disp_drops={disp_drops} | "
                f"zones {' '.join(zone_parts)}",
                flush=True,
            )

    # Cleanup
    print("\n[shutdown] stopping...")
    if not session_ended:
        try:
            report = session.end()
            report_image = make_report_image(report)
            cv.imwrite('logs/last_report.png', report_image)
            print("[session] report saved to logs/")
        except Exception as e:
            print(f"[session] report failed: {e}")

    if grabber is not None:
        grabber.stop()
    try:
        cap.release()
    except Exception:
        pass
    try:
        cv.destroyAllWindows()
    except Exception:
        pass
    if fb_display:
        try:
            fb_display.clear()
        except Exception as e:
            print(f"[display] clear failed: {e}")
        # Kick fbcon to redraw the TTY so the console isn't stuck on the last frame.
        # Best-effort: requires write access to /sys/class/vtconsole/vtcon1/bind (root).
        import os as _os
        for path in ("/sys/class/vtconsole/vtcon1/bind",):
            try:
                with open(path, "w") as f:
                    f.write("0\n")
                with open(path, "w") as f:
                    f.write("1\n")
                print("[display] fbcon rebound — console restored")
                break
            except (PermissionError, FileNotFoundError):
                pass
        else:
            print("[display] framebuffer cleared. If the screen still looks frozen, run:")
            print("           sudo sh -c 'echo 0 > /sys/class/vtconsole/vtcon1/bind; "
                  "echo 1 > /sys/class/vtconsole/vtcon1/bind'")
    print("[shutdown] done")


def pre_process_landmark(landmark_list):
    if len(landmark_list) == 0:
        return []
    temp = copy.deepcopy(landmark_list)
    base_x, base_y = temp[0][0], temp[0][1]
    temp = [[p[0]-base_x, p[1]-base_y] for p in temp]
    temp = list(itertools.chain.from_iterable(temp))
    max_val = max(map(abs, temp))
    return [n / max_val for n in temp]


if __name__ == '__main__':
    main()
