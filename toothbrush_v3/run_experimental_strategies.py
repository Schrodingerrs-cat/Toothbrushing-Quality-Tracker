"""
Experimental pipelines for comparing CNN vs ORB/template scheduling strategies.

Usage examples (from toothbrush_v3/):

Baseline (ORB tracking):
  python3 run_experimental_strategies.py \
    --model models/detector_v3_mobilenet_160.onnx \
    --strategy baseline --display

Template matching:
  python3 run_experimental_strategies.py \
    --model models/detector_v3_mobilenet_160.onnx \
    --strategy template --display

Batch-3 anchors:
  python3 run_experimental_strategies.py \
    --model models/detector_v3_mobilenet_160.onnx \
    --strategy batch3 --display

Optical flow:
  python3 run_experimental_strategies.py \
    --model models/detector_v3_mobilenet_160.onnx \
    --strategy optical_flow --display
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import time
from collections import deque

import cv2
import numpy as np

from tracking.detector import CNNDetector
from tracking.orb_tracker import ORBTracker
from tracking.frame_diff import FrameDiffROI
from tracking.template_tracker import TemplateTracker
from session.brushing_session import BrushingSession


# ---------- Shared helpers ----------

def draw_stats_and_bbox(frame, bbox, conf, method, pipeline_stats,
                        conf_threshold, detection_interval,
                        display_w, display_h, fps_ts):
    if frame is None:
        return None
    h, w = frame.shape[:2]
    scale = min(display_w / w, display_h / h, 2.0)
    show_w, show_h = int(w * scale), int(h * scale)
    display_frame = cv2.resize(frame, (show_w, show_h))

    # FPS tracking
    now_ts = time.perf_counter()
    fps_ts.append(now_ts)
    fps_ts[:] = [t for t in fps_ts if now_ts - t <= 1.0]
    fps = len(fps_ts) / 1.0 if fps_ts else 0.0

    s = pipeline_stats
    lines = [
        f"method: {method}  conf: {conf:.2f}  (threshold {conf_threshold})",
        f"CNN: {s.get('cnn',0)}  ORB: {s.get('orb',0)}  TEMPLATE: {s.get('template',0)}  FLOW: {s.get('flow',0)}  frame_diff: {s.get('frame_diff',0)}  failures: {s.get('failures',0)}",
        f"FPS: {fps:.1f}  interval: {detection_interval}",
    ]
    y0 = 24
    for i, line in enumerate(lines):
        y = y0 + i * 22
        cv2.putText(display_frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 2)
        cv2.putText(display_frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)

    if bbox:
        x, y, w, h = bbox
        sx, sy = int(x * scale), int(y * scale)
        sw, sh = int(w * scale), int(h * scale)
        cv2.rectangle(display_frame, (sx, sy), (sx + sw, sy + sh),
                      (0, 255, 0), 2)
        label = f"{method} {conf:.2f}"
        cv2.putText(display_frame, label,
                    (sx, max(20, sy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1)

    return display_frame


# ---------- Strategy 1: baseline (current v2 behaviour) ----------

class BaselinePipeline:
    """
    Mirrors current TrackingPipeline logic: periodic CNN + ORB + frame_diff.
    """

    def __init__(self, model_path, img_size=224,
                 confidence_threshold=0.85, detection_interval=60,
                 grayscale=True):
        self.detector = CNNDetector(model_path, img_size=img_size, grayscale=grayscale)
        self.orb = ORBTracker()
        self.frame_diff = FrameDiffROI()
        self.conf_threshold = confidence_threshold
        self.detection_interval = detection_interval
        self.is_tracking = False
        self.frames_since_detection = 0
        self.last_bbox = None
        self._force_cnn_roi = None
        self._orb_updates_since_cnn = 0
        # stats keys are shared across strategies so printing is simple
        self.stats = {"cnn": 0, "orb": 0, "template": 0, "flow": 0, "frame_diff": 0, "failures": 0}

    def _detect_fullframe_multiscale(self, frame):
        # Same as current v2: 1x and 0.5x, choose best by confidence
        bbox1, conf1 = self.detector.detect(frame, roi=None)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 2, h // 2))
        bbox2, conf2 = self.detector.detect(small, roi=None)
        if bbox2 is not None:
            x, y, bw, bh = bbox2
            bbox2 = (x * 2, y * 2, bw * 2, bh * 2)
        if bbox1 is None and bbox2 is None:
            return None, max(conf1, conf2)
        if bbox1 is None:
            return bbox2, conf2
        if bbox2 is None:
            return bbox1, conf1
        return (bbox1, conf1) if conf1 >= conf2 else (bbox2, conf2)

    def process_frame(self, frame):
        self.frames_since_detection += 1
        need_cnn = (
            not self.is_tracking
            or self.frames_since_detection >= self.detection_interval
            or self._force_cnn_roi is not None
        )
        if need_cnn:
            roi = self._force_cnn_roi
            self._force_cnn_roi = None
            if roi is None:
                bbox, conf = self._detect_fullframe_multiscale(frame)
            else:
                bbox, conf = self.detector.detect(frame, roi=roi)
            if bbox and conf >= self.conf_threshold:
                self.orb.init(frame, bbox)
                self.frame_diff.set_last_bbox(bbox)
                self.last_bbox = bbox
                self.is_tracking = True
                self.frames_since_detection = 0
                self._orb_updates_since_cnn = 0
                self.stats["cnn"] += 1
                return bbox, conf, "cnn"
            else:
                self.is_tracking = False
                self.stats["failures"] += 1
                roi_hint = self.frame_diff.update(frame)
                if roi_hint is not None:
                    self._force_cnn_roi = roi_hint
                    self.stats["frame_diff"] += 1
                    return None, conf if bbox else 0.0, "frame_diff"
                return None, conf if bbox else 0.0, "none"

        # ORB path
        if self._orb_updates_since_cnn >= 15 and self.last_bbox is not None:
            self.orb.init(frame, self.last_bbox)
            self._orb_updates_since_cnn = 0
        bbox, conf = self.orb.update(frame)
        if bbox and conf >= 0.4:
            self.frame_diff.set_last_bbox(bbox)
            self.last_bbox = bbox
            self._orb_updates_since_cnn += 1
            self.stats["orb"] += 1
            return bbox, conf, "orb"
        self.is_tracking = False
        self.frames_since_detection = self.detection_interval
        self.stats["failures"] += 1
        roi_hint = self.frame_diff.update(frame)
        if roi_hint is not None:
            self._force_cnn_roi = roi_hint
            self.stats["frame_diff"] += 1
            return None, 0.0, "frame_diff"
        return None, 0.0, "none"


# ---------- Strategy 1b: template matching (v1-style) ----------

class TemplateMatchPipeline(BaselinePipeline):
    """
    v1 template matching logic, but using the v2-trained CNN model as the
    initializer/re-anchor.
    """

    def __init__(self, model_path, img_size=224,
                 confidence_threshold=0.85, detection_interval=60,
                 template_threshold=0.6, template_margin=0.5,
                 grayscale=True):
        super().__init__(
            model_path,
            img_size=img_size,
            confidence_threshold=confidence_threshold,
            detection_interval=detection_interval,
            grayscale=grayscale,
        )
        self.template = TemplateTracker(
            template_threshold=template_threshold,
            search_margin=template_margin,
        )

    def process_frame(self, frame):
        self.frames_since_detection += 1
        need_cnn = (
            not self.is_tracking
            or self.frames_since_detection >= self.detection_interval
            or self._force_cnn_roi is not None
        )

        if need_cnn:
            roi = self._force_cnn_roi
            self._force_cnn_roi = None
            if roi is None:
                bbox, conf = self._detect_fullframe_multiscale(frame)
            else:
                bbox, conf = self.detector.detect(frame, roi=roi)

            if bbox and conf >= self.conf_threshold:
                self.template.init(frame, bbox)
                self.frame_diff.set_last_bbox(bbox)
                self.last_bbox = bbox
                self.is_tracking = True
                self.frames_since_detection = 0
                self.stats["cnn"] += 1
                return bbox, conf, "cnn"

            self.is_tracking = False
            self.stats["failures"] += 1
            roi_hint = self.frame_diff.update(frame)
            if roi_hint is not None:
                self._force_cnn_roi = roi_hint
                self.stats["frame_diff"] += 1
                return None, conf if bbox else 0.0, "frame_diff"
            return None, conf if bbox else 0.0, "none"

        bbox, score = self.template.update(frame)
        if bbox and score >= self.template.template_threshold:
            self.frame_diff.set_last_bbox(bbox)
            self.last_bbox = bbox
            self.stats["template"] += 1
            return bbox, score, "template"

        self.is_tracking = False
        self.frames_since_detection = self.detection_interval
        self.stats["failures"] += 1
        roi_hint = self.frame_diff.update(frame)
        if roi_hint is not None:
            self._force_cnn_roi = roi_hint
            self.stats["frame_diff"] += 1
            return None, 0.0, "frame_diff"
        return None, 0.0, "none"


# ---------- Strategy 2: batch3 anchors ----------

class Batch3Pipeline(BaselinePipeline):
    """
    Every detection_interval frames, run CNN on the *last 3 frames* and
    use the median bbox as the new anchor for ORB.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._recent_frames = deque(maxlen=3)

    def process_frame(self, frame):
        self._recent_frames.append(frame.copy())
        self.frames_since_detection += 1
        need_cnn = (
            not self.is_tracking
            or self.frames_since_detection >= self.detection_interval
            or self._force_cnn_roi is not None
        )
        if need_cnn and len(self._recent_frames) == 3:
            # batch over the 3 buffered frames
            bboxes = []
            confs = []
            for f in self._recent_frames:
                b, c = self._detect_fullframe_multiscale(f)
                if b is not None:
                    bboxes.append(b)
                    confs.append(c)
            if bboxes:
                # median of centers as anchor
                centers = np.array(
                    [[x + w / 2.0, y + h / 2.0] for (x, y, w, h) in bboxes],
                    dtype=np.float32,
                )
                median_c = np.median(centers, axis=0)
                # choose bbox whose center is closest to median
                dists = np.linalg.norm(centers - median_c, axis=1)
                idx = int(np.argmin(dists))
                bbox = bboxes[idx]
                conf = confs[idx]
                if conf >= self.conf_threshold:
                    self.orb.init(frame, bbox)
                    self.frame_diff.set_last_bbox(bbox)
                    self.last_bbox = bbox
                    self.is_tracking = True
                    self.frames_since_detection = 0
                    self._orb_updates_since_cnn = 0
                    self.stats["cnn"] += 1
                    return bbox, conf, "cnn_batch3"
            # fall back to base behaviour if batch failed
            self._force_cnn_roi = None
            self.is_tracking = False
            self.stats["failures"] += 1
            roi_hint = self.frame_diff.update(frame)
            if roi_hint is not None:
                self._force_cnn_roi = roi_hint
                self.stats["frame_diff"] += 1
                return None, 0.0, "frame_diff"
            return None, 0.0, "none"
        # otherwise defer to baseline ORB logic
        return super().process_frame(frame)


# ---------- Strategy 3: sliding cache ----------

class SlidingCachePipeline(BaselinePipeline):
    """
    Run CNN more frequently (detect_every frames), keep a cache of the last
    K detections, and re-anchor ORB from the most recent good one.
    """

    def __init__(self, *args, detect_every=10, cache_size=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.detect_every = detect_every
        self.cache = deque(maxlen=cache_size)
        self.frame_index = 0

    def process_frame(self, frame):
        self.frame_index += 1

        ran_cnn = False
        if self.frame_index % self.detect_every == 0:
            # more frequent CNN, but no multiscale to keep cost down
            bbox, conf = self._detect_fullframe_multiscale(frame)
            if bbox and conf >= self.conf_threshold:
                self.cache.append((bbox, conf))
                self.orb.init(frame, bbox)
                self.frame_diff.set_last_bbox(bbox)
                self.last_bbox = bbox
                self.is_tracking = True
                self.frames_since_detection = 0
                self._orb_updates_since_cnn = 0
                self.stats["cnn"] += 1
                ran_cnn = True
                return bbox, conf, "cnn_sliding"

        if not ran_cnn and self.cache:
            # As an anchor, re-use the most recent cached bbox occasionally
            if self._orb_updates_since_cnn >= 15 and self.last_bbox is not None:
                anchor_bbox, _ = self.cache[-1]
                self.orb.init(frame, anchor_bbox)
                self._orb_updates_since_cnn = 0

        # ORB + frame_diff logic as in baseline, but with shorter effective interval
        return super().process_frame(frame)


# ---------- Strategy 4: CNN + optical flow ----------


class OpticalFlowPipeline:
    """
    Simple CNN + optical-flow tracker.
    Uses CNN periodically to re-initialize an OpticalFlowTracker, which
    tracks motion between CNN calls.
    """

    def __init__(self, model_path, img_size=224,
                 confidence_threshold=0.8, detection_interval=30,
                 grayscale=True):
        from tracking.optical_flow_tracker import OpticalFlowTracker

        self.detector = CNNDetector(model_path, img_size=img_size, grayscale=grayscale)
        self.flow_tracker = OpticalFlowTracker(flow_scale=0.5)
        self.conf_threshold = confidence_threshold
        self.detection_interval = detection_interval

        self.is_tracking = False
        self.frames_since_detection = 0
        self.last_bbox = None

        # Keep stats format compatible with other strategies
        self.stats = {"cnn": 0, "orb": 0, "flow": 0, "frame_diff": 0, "failures": 0}

    def process_frame(self, frame):
        self.frames_since_detection += 1

        need_cnn = (
            not self.is_tracking
            or self.frames_since_detection >= self.detection_interval
        )

        if need_cnn:
            bbox, conf = self.detector.detect(frame, roi=None)
            if bbox and conf >= self.conf_threshold:
                self.flow_tracker.init(frame, bbox)
                self.last_bbox = bbox
                self.is_tracking = True
                self.frames_since_detection = 0
                self.stats["cnn"] += 1
                return bbox, conf, "cnn"
            else:
                self.is_tracking = False
                self.stats["failures"] += 1
                return None, conf if bbox else 0.0, "none"

        # Optical flow tracking between CNN calls
        bbox, conf = self.flow_tracker.update(frame)
        if bbox and conf > 0.6:
            self.last_bbox = bbox
            self.stats["flow"] += 1
            return bbox, conf, "flow"

        # Lost tracking: force CNN on next frame
        self.is_tracking = False
        self.frames_since_detection = self.detection_interval
        self.stats["failures"] += 1
        return None, 0.0, "none"


# ---------- Strategy 5: CNN burst init + multi-reference ORB ----------


class BurstInitPipeline:
    """
    Run CNN in short bursts to build a stronger multi-reference ORB tracker.

    Idea:
      - Every detection_interval frames (or when not tracking), run CNN for a
        small burst of frames and collect several detections.
      - Initialize MultiReferenceORBTracker with those detections.
      - Between bursts, rely only on multi-reference ORB.
    """

    def __init__(
        self,
        model_path,
        img_size=args.img_size,
        confidence_threshold=0.8,
        detection_interval=30,
        burst_size=3,
        grayscale=True,
    ):
        from tracking.multi_orb_tracker import MultiReferenceORBTracker

        self.detector = CNNDetector(model_path, img_size=img_size, grayscale=grayscale)
        self.orb_tracker = MultiReferenceORBTracker(num_references=burst_size)

        self.conf_threshold = confidence_threshold
        self.detection_interval = detection_interval
        self.burst_size = burst_size

        # Burst state
        self.frame_count = 0
        self.frames_since_burst = 0
        self.burst_frame_idx = 0  # index within current burst
        self.burst_detections = []
        self.is_bursting = False

        self.is_tracking = False
        self.stats = {"cnn": 0, "orb": 0, "flow": 0, "frame_diff": 0, "failures": 0}

    def process_frame(self, frame):
        self.frame_count += 1

        # Decide whether to start a new burst
        if (not self.is_tracking) or (self.frames_since_burst >= self.detection_interval):
            if not self.is_bursting:
                self.is_bursting = True
                self.burst_frame_idx = 0
                self.burst_detections = []
                self.frames_since_burst = 0

        # Burst phase: run CNN on a small number of consecutive frames
        if self.is_bursting:
            bbox, conf = self.detector.detect(frame, roi=None)
            self.stats["cnn"] += 1
            if bbox and conf >= self.conf_threshold:
                # store a copy of frame so references are from the exact CNN frame
                self.burst_detections.append((bbox, conf, frame.copy()))

            self.burst_frame_idx += 1

            # End of burst window
            if self.burst_frame_idx >= self.burst_size:
                self.is_bursting = False

                if len(self.burst_detections) >= 2:
                    # Initialize multi-reference ORB tracker
                    self.orb_tracker.clear()
                    for det_bbox, _, det_frame in self.burst_detections:
                        self.orb_tracker.add_reference(det_frame, det_bbox)
                    self.is_tracking = True
                    self.frames_since_burst = 0

                    bbox0, conf0, _ = self.burst_detections[0]
                    return bbox0, conf0, "cnn_burst"
                else:
                    # Burst failed (too few confident detections)
                    self.is_tracking = False
                    self.stats["failures"] += 1
                    return None, 0.0, "burst_failed"

            # Still inside burst: show last good detection if any
            if self.burst_detections:
                bbox_last, conf_last, _ = self.burst_detections[-1]
                return bbox_last, conf_last, "cnn_burst"
            return None, 0.0, "cnn_burst"

        # Tracking phase: use multi-reference ORB only
        self.frames_since_burst += 1
        bbox, conf = self.orb_tracker.update(frame)
        if bbox and conf > 0.5:
            self.stats["orb"] += 1
            return bbox, conf, "orb_multi"

        # Lost tracking: mark failure; a new burst will be triggered next frame
        self.is_tracking = False
        self.stats["failures"] += 1
        return None, 0.0, "tracking_lost"


# ---------- Main loop (shared for all strategies) ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument(
        "--strategy",
        type=str,
        default="baseline",
        choices=["baseline", "template", "batch3", "sliding", "optical_flow", "burst_init"],
    )
    p.add_argument("--headless", action="store_true")
    p.add_argument("--display", action="store_true")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--conf_threshold", type=float, default=0.3)
    p.add_argument("--detection_interval", type=int, default=30)
    p.add_argument("--template_threshold", type=float, default=0.6)
    p.add_argument("--template_margin", type=float, default=0.5)
    p.add_argument("--img_size", type=int, default=160, help="Model input size (default: 160 for v3)")
    p.add_argument("--no_grayscale", action="store_true", help="Disable grayscale preprocessing")
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--display_width", type=int, default=960)
    p.add_argument("--display_height", type=int, default=720)
    args = p.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    grayscale = not args.no_grayscale

    if args.strategy == "baseline":
        pipeline = BaselinePipeline(
            str(model_path),
            img_size=args.img_size,
            confidence_threshold=args.conf_threshold,
            detection_interval=args.detection_interval,
            grayscale=grayscale,
        )
    elif args.strategy == "template":
        pipeline = TemplateMatchPipeline(
            str(model_path),
            img_size=args.img_size,
            confidence_threshold=args.conf_threshold,
            detection_interval=args.detection_interval,
            template_threshold=args.template_threshold,
            template_margin=args.template_margin,
            grayscale=grayscale,
        )
    elif args.strategy == "batch3":
        pipeline = Batch3Pipeline(
            str(model_path),
            img_size=args.img_size,
            confidence_threshold=args.conf_threshold,
            detection_interval=args.detection_interval,
            grayscale=grayscale,
        )
    elif args.strategy == "sliding":
        pipeline = SlidingCachePipeline(
            str(model_path),
            img_size=args.img_size,
            confidence_threshold=args.conf_threshold,
            detection_interval=args.detection_interval,
            detect_every=8,  # more frequent anchors
            cache_size=4,
            grayscale=grayscale,
        )
    elif args.strategy == "optical_flow":
        pipeline = OpticalFlowPipeline(
            str(model_path),
            img_size=args.img_size,
            confidence_threshold=args.conf_threshold,
            detection_interval=args.detection_interval,
            grayscale=grayscale,
        )
    else:  # burst_init
        pipeline = BurstInitPipeline(
            str(model_path),
            img_size=args.img_size,
            confidence_threshold=args.conf_threshold,
            detection_interval=args.detection_interval,
            burst_size=3,
            grayscale=grayscale,
        )

    session = BrushingSession(min_session_duration=args.duration)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    display_w, display_h = args.display_width, args.display_height

    window_name = f"Toothbrush v3 [{args.strategy}]"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, display_w, display_h)

    fps_ts = []
    session_started = False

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
            else:
                status = None

            vis = frame
            if not args.headless:
                # Hide counters until the user explicitly starts the session (SPACE),
                # so "failures" don't accumulate during pre-warmup / waiting time.
                if session_started:
                    stats_for_display = pipeline.stats
                else:
                    stats_for_display = {k: 0 for k in pipeline.stats.keys()}
                vis = draw_stats_and_bbox(
                    frame, bbox, conf, method,
                    stats_for_display,
                    args.conf_threshold,
                    args.detection_interval,
                    display_w, display_h, fps_ts,
                )
                cv2.imshow(window_name, vis)

            if args.headless and session_started and status:
                print(f"\r[{int(status['elapsed'])}s] "
                      f"{status['current_quadrant'] or '-'} ",
                      end="")

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if not session_started:
                    session.start_session()
                    session_started = True
                    # Start counters fresh at the moment the user clicks SPACE.
                    # Pipeline state (is_tracking/bboxes) can continue, but stats should
                    # represent only the active session window.
                    if hasattr(pipeline, "stats"):
                        pipeline.stats = {k: 0 for k in pipeline.stats.keys()}
                    fps_ts.clear()
                else:
                    _ = session.end_session()
                    session_started = False
            if key == ord("r"):
                # reset pipeline-like state if needed
                if hasattr(pipeline, "is_tracking"):
                    pipeline.is_tracking = False
                    pipeline.frames_since_detection = 0
                    pipeline.last_bbox = None
    finally:
        cap.release()
        cv2.destroyAllWindows()
        s = pipeline.stats
        print("\n--- Tracking stats (on exit) ---")
        print(f"  CNN runs:      {s['cnn']}")
        print(f"  ORB updates:   {s['orb']}")
        print(f"  TEMPLATE:      {s.get('template',0)}")
        print(f"  frame_diff:    {s['frame_diff']}")
        print(f"  failures:      {s['failures']}")
        print("-------------------------------")

    return 0


if __name__ == "__main__":
    sys.exit(main())