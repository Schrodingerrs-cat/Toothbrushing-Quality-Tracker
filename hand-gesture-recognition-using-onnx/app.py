#!/usr/bin/env python

import csv
import copy
import argparse
import itertools
import sys
import time
from pathlib import Path
from math import degrees
from collections import Counter
from collections import deque

import cv2 as cv
import numpy as np

from utils import CvFpsCalc
from utils.utils import rotate_and_crop_rectangle
from model import PalmDetection
from model import HandLandmark
from model import KeyPointClassifier
from model import PointHistoryClassifier
from utils.toothbrush_tracking import (
    BrushingMotionClassifier,
    BrushPositionEstimator,
    GripClassifier,
    HandMotionTracker,
    brush_bbox_overlaps_hand,
    classify_tooth_zone,
    expand_bbox_xyxy,
)
from utils.brushing_session import BrushingSession, IDLE_TIMEOUT_S
from utils.hud import draw_hud, draw_dashboard, make_report_image

# --- Import the full v3 tracking pipeline ---
_REPO_ROOT = Path(__file__).resolve().parent.parent
_V3_DIR = _REPO_ROOT / "toothbrush_v3"
if str(_V3_DIR) not in sys.path:
    sys.path.insert(0, str(_V3_DIR))
from tracking.pipeline import TrackingPipeline  # noqa: E402

_DEFAULT_TOOTHBRUSH_MODEL = _REPO_ROOT / "toothbrush_v3" / "models" / "detector_v3_lowlight_160.onnx"


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d',  '--device',                  type=int,   default=0)
    parser.add_argument('-im', '--image',                   type=str,   default='')
    parser.add_argument('-wi', '--width',   help='cap width',  type=int, default=640)
    parser.add_argument('-he', '--height',  help='cap height', type=int, default=480)
    parser.add_argument('-mdc','--min_detection_confidence', type=float, default=0.6)
    parser.add_argument('-dif','--disable_image_flip', action='store_true')
    parser.add_argument(
        '--toothbrush-model', type=str, default=str(_DEFAULT_TOOTHBRUSH_MODEL),
        help='Path to v3 toothbrush CNN (.onnx or .tflite). '
             'Default: v3_pi/models/detector_v3_lowlight_160_float32.tflite. '
             'Use none or empty to skip brush detection.',
    )
    parser.add_argument('--toothbrush-conf', type=float, default=0.3)
    parser.add_argument('--toothbrush-img-size', type=int, default=160)
    parser.add_argument(
        '--toothbrush-color', action='store_true',
        help='Use RGB preprocessing for the CNN (default: grayscale, matches v3).',
    )
    # v3 tracking pipeline options
    parser.add_argument('--tracker', type=str, default='none',
                        choices=['none', 'optflow', 'orb', 'mosse', 'kcf'],
                        help='Tracker backend for v3 pipeline (default: none = CNN every frame + Kalman)')
    parser.add_argument('--no-kalman', action='store_true',
                        help='Disable Kalman filter in the v3 pipeline')
    # Brush gate: CNN re-verify interval while tracking
    parser.add_argument(
        '--recheck-interval', type=int, default=90,
        help='While TRACKING, re-run CNN every N frames to verify brush still present. '
             'Default 90 (~3 s at 30 fps).',
    )
    parser.add_argument(
        '--recheck-miss-limit', type=int, default=3,
        help='Consecutive CNN re-check misses before dropping back to SCANNING.',
    )
    # Motion detection thresholds
    parser.add_argument(
        '--hand-speed-thresh', type=float, default=1.5,
        help='Mean hand motion across all landmarks (px/frame); below this the timer pauses.',
    )
    return parser.parse_args()


def draw_brush_overlay(image, brush_info):
    """
    Draw the estimated toothbrush position onto the frame.

    Draws:
    - A thick line for the brush shaft (tail → head)
    - A wider rectangle at the head end representing the bristle head
    - Small circles on the MCP knuckle joints used for the estimate
    - Angle text near the brush midpoint
    """
    head = tuple(brush_info["head_pt"].astype(int))
    tail = tuple(brush_info["tail_pt"].astype(int))
    knuckles = brush_info["knuckle_pts"].astype(int)
    angle = brush_info["angle_deg"]

    # Knuckle reference dots (small, semi-transparent feel via dark outline)
    for pt in knuckles:
        cv.circle(image, tuple(pt), 4, (0, 0, 0), -1, cv.LINE_AA)
        cv.circle(image, tuple(pt), 3, (0, 255, 200), -1, cv.LINE_AA)

    # Brush shaft
    cv.line(image, tail, head, (180, 80, 255), 4, cv.LINE_AA)

    # Brush head — a wider segment at the head end
    axis = brush_info["axis_vec"]
    perp = np.array([-axis[1], axis[0]])  # perpendicular in 2D
    head_f = brush_info["head_pt"]
    head_len = 18.0  # pixels of bristle head length
    head_w   = 8.0   # half-width of bristle head
    # Four corners of the bristle rectangle
    tip = head_f + axis * head_len
    corners = np.array([
        head_f + perp * head_w,
        head_f - perp * head_w,
        tip    - perp * head_w,
        tip    + perp * head_w,
    ], dtype=np.int32)
    cv.fillPoly(image, [corners], (255, 120, 200), cv.LINE_AA)
    cv.polylines(image, [corners], True, (180, 80, 255), 2, cv.LINE_AA)

    # Angle label
    mid = ((head[0] + tail[0]) // 2, (head[1] + tail[1]) // 2 - 12)
    cv.putText(image, f'{angle:.0f} deg', mid,
               cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv.LINE_AA)
    cv.putText(image, f'{angle:.0f} deg', mid,
               cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 255), 1, cv.LINE_AA)

    return image


def main():
    args = get_args()

    cap_device = args.image if args.image else args.device
    cap_width  = args.width
    cap_height = args.height
    min_detection_confidence = args.min_detection_confidence

    lines_hand = [
        [0,1],[1,2],[2,3],[3,4],
        [0,5],[5,6],[6,7],[7,8],
        [5,9],[9,10],[10,11],[11,12],
        [9,13],[13,14],[14,15],[15,16],
        [13,17],[17,18],[18,19],[19,20],[0,17],
    ]

    cap = cv.VideoCapture(cap_device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH,  cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)
    cap_fps = cap.get(cv.CAP_PROP_FPS)
    fourcc  = cv.VideoWriter_fourcc('m','p','4','v')
    video_writer = cv.VideoWriter(
        filename='output.mp4', fourcc=fourcc, fps=cap_fps,
        frameSize=(cap_width, cap_height),
    )

    palm_detection            = PalmDetection(score_threshold=min_detection_confidence)
    hand_landmark             = HandLandmark()
    keypoint_classifier       = KeyPointClassifier()
    point_history_classifier  = PointHistoryClassifier()

    with open('model/keypoint_classifier/keypoint_classifier_label.csv',
              encoding='utf-8-sig') as f:
        keypoint_classifier_labels = [row[0] for row in csv.reader(f)]
    with open('model/point_history_classifier/point_history_classifier_label.csv',
              encoding='utf-8-sig') as f:
        point_history_classifier_labels = [row[0] for row in csv.reader(f)]

    cvFpsCalc = CvFpsCalc(buffer_len=10)

    history_length = 16
    point_history    = {}
    pre_point_history = {}
    gesture_history_length = 10
    finger_gesture_history = {}

    # --- per-hand toothbrush tracking state ---
    motion_classifiers: dict = {}
    zone_histories:     dict = {}
    brush_estimators:   dict = {}   # trackid → BrushPositionEstimator
    hand_motion_trackers: dict = {} # trackid → HandMotionTracker
    grip_classifiers:   dict = {}   # trackid → GripClassifier

    # --- v3 tracking pipeline (replaces bare CNN detector) ---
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
                # Tighter intervals for hand-held brush in gesture context
                interval_stable=15,
                interval_normal=10,
                interval_unstable=5,
                confirm_frames=1,
                drop_frames=5,
                ema_alpha=0.3,
            )
            print(f"[toothbrush v3 pipeline] loaded {tb_path}")
        except Exception as e:
            print(f"[toothbrush v3 pipeline] disabled: {e}")
            tb_pipeline = None
    elif tb_raw:
        print(f"[toothbrush v3 pipeline] file not found: {tb_path} — brush detection disabled")

    # --- session-level quality monitor ---
    session: BrushingSession = BrushingSession(log_dir="logs")
    last_hand_time: float    = time.monotonic()
    session_ended:  bool     = False
    report_image             = None    # shown at end of session

    palm_trackid_cxcy = {}
    mode      = 0
    wh_ratio  = cap_width / cap_height
    auto      = False
    prev_number = -1
    image       = None

    # --- Brush gate state machine ---
    # States: "SCANNING" (looking for brush), "TRACKING" (brush confirmed in hand)
    brush_gate_state    = "SCANNING"
    recheck_counter     = 0        # frames since last CNN re-verify
    recheck_miss_streak = 0        # consecutive CNN misses while TRACKING
    last_confirmed_bbox = None     # last CNN-confirmed brush bbox

    while True:
        fps = cvFpsCalc.get()
        tb_bbox = None
        tb_conf = 0.0
        brush_ok = True

        key = (cv.waitKey(1) if not args.image
               else cv.waitKey(0) if image is not None and args.image
               else cv.waitKey(1))
        if key == 27:   # ESC — end session and show report
            if not session_ended:
                report = session.end()
                report_image = make_report_image(report)
                session_ended = True
            break
        number, mode, auto, prev_number = select_mode(key, mode, auto, prev_number)

        ret, image = cap.read()
        if not ret:
            break
        image = image if args.disable_image_flip else cv.flip(image, 1)
        debug_image = copy.deepcopy(image)

        # ============================================================= PalmDetection
        hands = palm_detection(image)

        rects = []
        not_rotate_rects = []
        rects_tuple = None
        cropted_rotated_hands_images = []

        hand_detected_this_frame = len(hands) > 0

        if not hand_detected_this_frame:
            palm_trackid_cxcy = {}
            motion_classifiers.clear()
            zone_histories.clear()
            brush_estimators.clear()
            hand_motion_trackers.clear()
            grip_classifiers.clear()

            # Check idle timeout → auto-end session
            idle_s = time.monotonic() - last_hand_time
            if idle_s >= IDLE_TIMEOUT_S and not session_ended:
                report = session.end()
                report_image = make_report_image(report)
                session_ended = True
            if not session_ended:
                session.keepalive()

        else:
            last_hand_time = time.monotonic()
            # If a new session is needed after a previous one ended, restart
            if session_ended:
                session       = BrushingSession(log_dir="logs")
                session_ended = False
                report_image  = None

        palm_trackid_box_x1y1s = {}

        if len(hands) > 0:
            for hand in hands:
                sqn_rr_size     = hand[0]
                rotation        = hand[1]
                sqn_rr_center_x = hand[2]
                sqn_rr_center_y = hand[3]

                cx   = int(sqn_rr_center_x * cap_width)
                cy   = int(sqn_rr_center_y * cap_height)
                xmin = int((sqn_rr_center_x - (sqn_rr_size / 2)) * cap_width)
                xmax = int((sqn_rr_center_x + (sqn_rr_size / 2)) * cap_width)
                ymin = int((sqn_rr_center_y - (sqn_rr_size * wh_ratio / 2)) * cap_height)
                ymax = int((sqn_rr_center_y + (sqn_rr_size * wh_ratio / 2)) * cap_height)
                xmin = max(0, xmin);  xmax = min(cap_width, xmax)
                ymin = max(0, ymin);  ymax = min(cap_height, ymax)
                degree = degrees(rotation)
                rects.append([cx, cy, (xmax-xmin), (ymax-ymin), degree])

            rects = np.asarray(rects, dtype=np.float32)
            cropted_rotated_hands_images = rotate_and_crop_rectangle(
                image=image, rects_tmp=rects,
                operation_when_cropping_out_of_range='padding',
            )

            for rect in rects:
                rects_tuple = ((rect[0], rect[1]), (rect[2], rect[3]), rect[4])
                box = cv.boxPoints(rects_tuple).astype(np.intp)
                cv.drawContours(debug_image, [box], 0, (0,0,255), 2, cv.LINE_AA)

                rcx = int(rect[0]); rcy = int(rect[1])
                half_w = int(rect[2] // 2); half_h = int(rect[3] // 2)
                x1 = rcx - half_w; y1 = rcy - half_h
                x2 = rcx + half_w; y2 = rcy + half_h
                text_x = max(min(x1, cap_width-120), 10)
                text_y = max(min(y1-15, cap_height-20), 45)
                not_rotate_rects.append([rcx, rcy, x1, y1, x2, y2, 0])
                cv.putText(debug_image, f'{y2-y1}x{x2-x1}', (text_x, text_y),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2, cv.LINE_AA)
                cv.putText(debug_image, f'{y2-y1}x{x2-x1}', (text_x, text_y),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (59,255,255), 1, cv.LINE_AA)
                cv.rectangle(debug_image, (x1,y1), (x2,y2), (0,128,255), 2, cv.LINE_AA)
                cv.circle(debug_image, (rcx, rcy), 3, (0,255,255), -1)

                base_point = np.asarray([rcx, rcy], dtype=np.float32)
                points = np.asarray(list(palm_trackid_cxcy.values()), dtype=np.float32)
                if len(points) > 0:
                    diff_val        = points - base_point
                    all_dist        = np.linalg.norm(diff_val, axis=1)
                    nearest_trackid = np.argmin(all_dist)
                    nearest_dist    = all_dist[nearest_trackid]
                    new_trackid     = int(nearest_trackid) + 1
                    if nearest_dist > 100:
                        new_trackid = next(iter(reversed(palm_trackid_cxcy))) + 1
                else:
                    new_trackid = 1

                palm_trackid_cxcy[new_trackid]         = [rcx, rcy]
                palm_trackid_box_x1y1s[new_trackid]    = [x1, y1]

            # --- v3 tracking pipeline: brush gate state machine ---
            brush_ok = False
            tb_bbox = None
            tb_conf = 0.0
            tb_method = "none"
            if tb_pipeline is not None:
                if brush_gate_state == "SCANNING":
                    # Run CNN every frame until brush found overlapping a hand
                    tb_bbox, tb_conf, tb_method = tb_pipeline.process_frame(image)
                    if tb_bbox is not None and tb_pipeline.is_tracking:
                        # Check brush bbox overlaps any detected hand
                        for nrr in not_rotate_rects:
                            _, _, hx1, hy1, hx2, hy2, _ = nrr
                            if brush_bbox_overlaps_hand(tb_bbox, hx1, hy1, hx2, hy2):
                                brush_gate_state = "TRACKING"
                                recheck_counter = 0
                                recheck_miss_streak = 0
                                last_confirmed_bbox = tb_bbox
                                brush_ok = True
                                print("[brush-gate] SCANNING → TRACKING (brush in hand)")
                                break
                elif brush_gate_state == "TRACKING":
                    brush_ok = True
                    recheck_counter += 1
                    # Periodic re-verify: run CNN every N frames
                    if recheck_counter >= args.recheck_interval:
                        recheck_counter = 0
                        tb_bbox, tb_conf, tb_method = tb_pipeline.process_frame(image)
                        if tb_bbox is not None:
                            # Verify still overlaps hand
                            overlap = False
                            for nrr in not_rotate_rects:
                                _, _, hx1, hy1, hx2, hy2, _ = nrr
                                if brush_bbox_overlaps_hand(tb_bbox, hx1, hy1, hx2, hy2):
                                    overlap = True
                                    break
                            if overlap:
                                recheck_miss_streak = 0
                                last_confirmed_bbox = tb_bbox
                            else:
                                recheck_miss_streak += 1
                        else:
                            recheck_miss_streak += 1

                        if recheck_miss_streak >= args.recheck_miss_limit:
                            brush_gate_state = "SCANNING"
                            brush_ok = False
                            last_confirmed_bbox = None
                            print("[brush-gate] TRACKING → SCANNING (brush lost)")
                    else:
                        # Between re-checks: use last confirmed bbox for display
                        tb_bbox = last_confirmed_bbox
                        tb_conf = 0.0  # no fresh CNN score
                        tb_method = "cached"
            else:
                # No CNN pipeline — trust hand landmarks unconditionally
                brush_ok = True

        # ============================================================= HandLandmark
        if len(cropted_rotated_hands_images) > 0:
            hand_landmarks, rotated_image_size_leftrights = hand_landmark(
                images=cropted_rotated_hands_images, rects=rects,
            )

            if len(hand_landmarks) > 0:
                pre_processed_landmarks      = []
                pre_processed_point_histories = []
                primary_tid = next(iter(palm_trackid_box_x1y1s))

                for (trackid, x1y1), landmark, rotated_image_size_leftright, not_rotate_rect in \
                    zip(palm_trackid_box_x1y1s.items(), hand_landmarks,
                        rotated_image_size_leftrights, not_rotate_rects):

                    x1, y1 = x1y1
                    rotated_image_width, _, left_hand_0_or_right_hand_1 = rotated_image_size_leftright
                    thick_coef = rotated_image_width / 400
                    lines = np.asarray([
                        np.array([landmark[point] for point in line]).astype(np.int32)
                        for line in lines_hand
                    ])
                    radius = int(1 + thick_coef * 5)
                    cv.polylines(debug_image, lines, False, (255,0,0), int(radius), cv.LINE_AA)
                    _ = [cv.circle(debug_image, (int(x), int(y)), radius, (0,128,255), -1)
                         for x, y in landmark[:, :2]]

                    left_hand_0_or_right_hand_1 = (
                        left_hand_0_or_right_hand_1 if args.disable_image_flip
                        else (1 - left_hand_0_or_right_hand_1)
                    )
                    handedness = 'Left ' if left_hand_0_or_right_hand_1 == 0 else 'Right'
                    _, _, x1, y1, _, _, _ = not_rotate_rect
                    text_x = max(min(x1, cap_width-120), 10)
                    text_y = max(min(y1-70, cap_height-70), 20)

                    cv.putText(debug_image, f'trackid:{trackid} {handedness}',
                               (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.8,
                               (0,0,0), 2, cv.LINE_AA)
                    cv.putText(debug_image, f'trackid:{trackid} {handedness}',
                               (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.8,
                               (59,255,255), 1, cv.LINE_AA)

                    # --- grip detection ---
                    lm_float = np.asarray(landmark, dtype=np.float64)
                    gc = grip_classifiers.setdefault(trackid, GripClassifier())
                    is_gripping, grip_conf = gc.update(lm_float)

                    # --- toothbrush tracking (only when brush gate OK) ---
                    mc = motion_classifiers.setdefault(trackid, BrushingMotionClassifier(window=20))
                    zh = zone_histories.setdefault(trackid, deque(maxlen=30))

                    mc.update(lm_float)
                    motion_label = mc.classify()
                    raw_zone     = classify_tooth_zone(lm_float)
                    zh.append(raw_zone)
                    smoothed_zone = Counter(zh).most_common(1)[0][0]
                    zone_str = f'{smoothed_zone[0]} {smoothed_zone[1]} ({smoothed_zone[2]})'

                    tb_y = text_y + 40

                    # Grip indicator
                    grip_color = (0, 220, 100) if is_gripping else (0, 100, 220)
                    grip_label = f'Grip:{grip_conf:.2f} {"YES" if is_gripping else "NO"}'
                    cv.putText(debug_image, grip_label,
                               (text_x, tb_y), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                               (0,0,0), 2, cv.LINE_AA)
                    cv.putText(debug_image, grip_label,
                               (text_x, tb_y), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                               grip_color, 1, cv.LINE_AA)

                    if brush_ok:
                        # Show motion/zone only when brush confirmed
                        cv.putText(debug_image, f'Motion:{motion_label}',
                                   (text_x, tb_y+20), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                                   (0,0,0), 2, cv.LINE_AA)
                        cv.putText(debug_image, f'Motion:{motion_label}',
                                   (text_x, tb_y+20), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                                   (0,200,255), 1, cv.LINE_AA)
                        cv.putText(debug_image, f'Zone:{zone_str}',
                                   (text_x, tb_y+40), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                                   (0,0,0), 2, cv.LINE_AA)
                        cv.putText(debug_image, f'Zone:{zone_str}',
                                   (text_x, tb_y+40), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                                   (0,200,255), 1, cv.LINE_AA)

                    # --- brush position estimation (always, for visual feedback) ---
                    bpe = brush_estimators.setdefault(trackid, BrushPositionEstimator())
                    brush = bpe.update(lm_float)
                    if brush_ok:
                        debug_image = draw_brush_overlay(debug_image, brush)

                    # --- feed the session quality monitor (first/primary hand only) ---
                    if trackid == primary_tid:
                        hmt = hand_motion_trackers.setdefault(
                            trackid, HandMotionTracker(window=12)
                        )
                        hmt.update(lm_float)
                        hand_speed = hmt.mean_speed()
                        timer_active = True
                        pause_reason = ""
                        if not brush_ok:
                            timer_active = False
                            pause_reason = "No brush in hand"
                        elif hand_speed < args.hand_speed_thresh:
                            timer_active = False
                            pause_reason = "Hand not moving"
                        session.update(
                            zone=smoothed_zone,
                            motion=motion_label,
                            timer_active=timer_active,
                            pause_reason=pause_reason,
                        )

                    # --- relative / normalised landmark conversion ---
                    pre_processed_landmark = pre_process_landmark(landmark)
                    pre_processed_landmarks.append(pre_processed_landmark)

                pre_processed_point_histories = pre_process_point_history(
                    image_width=debug_image.shape[1],
                    image_height=debug_image.shape[0],
                    point_history=point_history,
                )

                logging_csv(number, mode, trackid,
                            pre_processed_landmark, pre_processed_point_histories)

                hand_sign_ids = keypoint_classifier(
                    np.asarray(pre_processed_landmarks, dtype=np.float32)
                )
                for (trackid, x1y1), landmark, hand_sign_id in zip(
                    palm_trackid_box_x1y1s.items(), hand_landmarks, hand_sign_ids
                ):
                    x1, y1 = x1y1
                    point_history.setdefault(trackid, deque(maxlen=history_length))
                    if hand_sign_id == 2:
                        point_history[trackid].append(list(landmark[8]))
                    else:
                        point_history[trackid].append([0, 0])

                if len(pre_point_history) > 0:
                    temp_point_history = copy.deepcopy(point_history)
                    for track_id, points in temp_point_history.items():
                        if track_id in pre_point_history:
                            if points == pre_point_history[track_id]:
                                _ = point_history.pop(track_id, None)
                pre_point_history = copy.deepcopy(point_history)

                finger_gesture_ids  = None
                temp_trackid_x1y1s  = {}
                temp_pre_processed_point_history = []
                for (trackid, x1y1), pre_processed_point_history in zip(
                    palm_trackid_box_x1y1s.items(), pre_processed_point_histories
                ):
                    phl = len(pre_processed_point_history)
                    if phl > 0 and phl % (history_length * 2) == 0:
                        temp_trackid_x1y1s[trackid] = x1y1
                        temp_pre_processed_point_history.append(pre_processed_point_history)
                if len(temp_pre_processed_point_history) > 0:
                    finger_gesture_ids = point_history_classifier(
                        temp_pre_processed_point_history
                    )

                if finger_gesture_ids is not None:
                    for (trackid, x1y1), finger_gesture_id in zip(
                        temp_trackid_x1y1s.items(), finger_gesture_ids
                    ):
                        x1, y1 = x1y1
                        trackid_str = str(trackid)
                        finger_gesture_history.setdefault(
                            trackid_str, deque(maxlen=gesture_history_length)
                        )
                        finger_gesture_history[trackid_str].append(int(finger_gesture_id))
                        most_common_fg_id = Counter(
                            finger_gesture_history[trackid_str]
                        ).most_common()
                        text_x = max(min(x1, cap_width-120), 10)
                        text_y = max(min(y1-45, cap_height-45), 20)
                        classifier_label = point_history_classifier_labels[most_common_fg_id[0][0]]
                        cv.putText(debug_image, f'{classifier_label}',
                                   (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX,
                                   0.8, (0,0,0), 2, cv.LINE_AA)
                        cv.putText(debug_image, f'{classifier_label}',
                                   (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX,
                                   0.8, (59,255,255), 1, cv.LINE_AA)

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
            motion_classifiers.clear()
            zone_histories.clear()
            brush_estimators.clear()
            hand_motion_trackers.clear()
            grip_classifiers.clear()

        # --- Brush gate state banner ---
        if tb_pipeline is not None:
            if brush_gate_state == "SCANNING":
                banner = "SCANNING — looking for toothbrush..."
                banner_color = (0, 180, 240)  # amber
                cv.putText(debug_image, banner,
                           (cap_width // 2 - 180, cap_height - 14),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv.LINE_AA)
                cv.putText(debug_image, banner,
                           (cap_width // 2 - 180, cap_height - 14),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, banner_color, 1, cv.LINE_AA)

        # --- Toothbrush v3 pipeline box ---
        if tb_bbox is not None and tb_pipeline is not None:
            bx, by, bw, bh = tb_bbox
            # Green when tracking confirmed, yellow when searching
            box_color = (60, 220, 120) if brush_ok else (0, 200, 240)
            cv.rectangle(
                debug_image, (bx, by), (bx + bw, by + bh),
                box_color, 2, cv.LINE_AA,
            )
            state_label = brush_gate_state
            label_text = f"{state_label} {tb_method}"
            if tb_conf > 0:
                label_text += f" {tb_conf:.2f}"
            cv.putText(
                debug_image, label_text,
                (bx, max(18, by - 4)),
                cv.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1, cv.LINE_AA,
            )

        # --- Draw quality HUD onto webcam frame ---
        if not session_ended:
            debug_image = draw_hud(debug_image, session.get_hud())

        debug_image = draw_point_history(debug_image, point_history)
        debug_image = draw_info(debug_image, fps, mode, number, auto)

        cv.imshow('Hand Gesture Recognition', debug_image)

        # --- Dashboard window (separate) ---
        if not session_ended:
            dash = draw_dashboard(session.get_hud())
            cv.imshow('Brushing Dashboard', dash)

        # --- Show report when session ends ---
        if session_ended and report_image is not None:
            cv.imshow('Session Report', report_image)
            cv.imwrite('logs/last_report.png', report_image)

        video_writer.write(debug_image)

    # Cleanup
    if not session_ended:
        report = session.end()
        report_image = make_report_image(report)
        cv.imwrite('logs/last_report.png', report_image)

    if video_writer:
        video_writer.release()
    if cap:
        cap.release()
    cv.destroyAllWindows()


# ============================================================
# Unchanged helper functions from the original repo
# ============================================================

def select_mode(key, mode, auto=False, prev_number=-1):
    number = -1
    if 48 <= key <= 57:
        number = key - 48
        prev_number = number
    if key == 110: mode = 0
    if key == 107: mode = 1
    if key == 104: mode = 2
    if key == 97:  auto = not auto
    if auto and prev_number != -1:
        number = prev_number
    else:
        if not auto:
            prev_number = -1
    return number, mode, auto, prev_number


def pre_process_landmark(landmark_list):
    if len(landmark_list) == 0:
        return []
    temp = copy.deepcopy(landmark_list)
    base_x, base_y = temp[0][0], temp[0][1]
    temp = [[p[0]-base_x, p[1]-base_y] for p in temp]
    temp = list(itertools.chain.from_iterable(temp))
    max_val = max(map(abs, temp))
    return [n / max_val for n in temp]


def pre_process_point_history(image_width, image_height, point_history):
    if len(point_history) == 0:
        return []
    temp = copy.deepcopy(point_history)
    result = []
    for trackid, points in temp.items():
        base_x, base_y = points[0][0], points[0][1]
        rel = [[(p[0]-base_x)/image_width, (p[1]-base_y)/image_height] for p in points]
        result.append(list(itertools.chain.from_iterable(rel)))
    return result


def logging_csv(number, mode, trackid, landmark_list, point_histories):
    if mode == 1 and (0 <= number <= 9):
        with open('model/keypoint_classifier/keypoint.csv', 'a', newline='') as f:
            csv.writer(f).writerow([number, trackid, *landmark_list])
    if mode == 2 and (0 <= number <= 9):
        with open('model/point_history_classifier/point_history.csv', 'a', newline='') as f:
            w = csv.writer(f)
            for ph in point_histories:
                w.writerow([number, trackid, *ph])


def draw_point_history(image, point_history):
    _ = [
        cv.circle(image, (point[0], point[1]), 1+int(index/2), (152,251,152), 2)
        for trackid, points in point_history.items()
        for index, point in enumerate(points)
        if point[0] != 0 and point[1] != 0
    ]
    return image


def draw_info(image, fps, mode, number, auto):
    cv.putText(image, f'FPS:{fps}', (10,30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (0,0,0), 4, cv.LINE_AA)
    cv.putText(image, f'FPS:{fps}', (10,30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (255,255,255), 2, cv.LINE_AA)
    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, f'MODE:{mode_string[mode-1]}', (10,90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
        if 0 <= number <= 9:
            cv.putText(image, f'NUM:{number}', (10,110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
    cv.putText(image, f'AUTO:{auto}', (10,130),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv.LINE_AA)
    return image


if __name__ == '__main__':
    main()
