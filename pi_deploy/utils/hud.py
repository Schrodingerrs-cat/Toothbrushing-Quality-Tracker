"""
utils/hud.py
============
OpenCV drawing functions for the toothbrushing quality HUD.

Three outputs
-------------
1. draw_hud(image, hud)
   Live overlay drawn directly onto the webcam frame.
   Shows: timer ring, 6-zone coverage grid, motion badge, fault alert.

2. draw_dashboard(image, hud)
   Separate 480×640 window updated every frame.
   Shows: per-zone progress bars, motion breakdown, ADA pass/fail badges.

3. make_report_image(report) -> np.ndarray
   End-of-session summary card (640×480, BGR).
   Suitable for cv2.imshow or cv2.imwrite.

All functions return the (possibly modified) image so callers can chain them.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils.brushing_session import CANONICAL_ZONES, ADA_TOTAL_MIN_S, ADA_ZONE_MIN_S, HUDState

# ---------------------------------------------------------------------------
# Colour palette (BGR)
# ---------------------------------------------------------------------------
C_WHITE    = (255, 255, 255)
C_BLACK    = (0,   0,   0)
C_GRAY     = (140, 140, 140)
C_GREEN    = (80,  200, 80)
C_AMBER    = (40,  180, 240)   # OpenCV BGR: amber looks yellow-orange
C_RED      = (60,  60,  220)
C_BLUE     = (220, 130, 40)
C_TEAL     = (180, 200, 60)
C_DARK_BG  = (30,  30,  30)

# Shadow / outline trick: draw text twice (dark offset then light)
def _put(img, text, pos, scale=0.55, color=C_WHITE, thickness=1):
    x, y = pos
    cv2.putText(img, text, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                C_BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def _bar(img, x, y, w, h, frac, fg=C_GREEN, bg=(60, 60, 60)):
    """Horizontal progress bar."""
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    fill = int(w * min(max(frac, 0.0), 1.0))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), fg, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), C_GRAY, 1)


# ---------------------------------------------------------------------------
# 1.  Live webcam HUD overlay
# ---------------------------------------------------------------------------
_ZONE_LABEL = {
    ("upper", "left_molars"):  "UL",
    ("upper", "right_molars"): "UR",
    ("lower", "left_molars"):  "LL",
    ("lower", "right_molars"): "LR",
}

def draw_hud(image: np.ndarray, hud: HUDState) -> np.ndarray:
    """
    Lightweight overlay drawn on the live webcam frame.
    Top-left: timer arc + elapsed / target.
    Top-right: 6-zone coverage mini-grid.
    Bottom strip: motion badge + fault alert (fades after 5 s).
    """
    h, w = image.shape[:2]

    # --- Timer arc (top-left corner) ---
    cx, cy, r = 46, 46, 36
    frac = min(hud.elapsed_s / hud.total_target_s, 1.0)
    arc_color = C_GREEN if frac >= 1.0 else (C_AMBER if frac > 0.5 else C_RED)

    # background circle
    cv2.circle(image, (cx, cy), r, (50, 50, 50), 3, cv2.LINE_AA)
    # progress arc (OpenCV draws CW from 3-o'clock; we start at 12-o'clock = -90°)
    if frac > 0:
        cv2.ellipse(image, (cx, cy), (r, r), -90, 0, int(360 * frac),
                    arc_color, 3, cv2.LINE_AA)
    mins  = int(hud.elapsed_s) // 60
    secs  = int(hud.elapsed_s) % 60
    _put(image, f"{mins}:{secs:02d}", (cx - 18, cy + 5), scale=0.55, color=C_WHITE)
    if hud.timer_paused and hud.pause_reason:
        _put(image, "PAUSED", (cx - 22, cy + 22), scale=0.42, color=C_AMBER)

    # --- Zone coverage grid (top-right) ---
    # 2 cols (left, right) × 2 rows (upper, lower)
    gx, gy = w - 90, 10
    cell_w, cell_h, gap = 36, 22, 4
    row_labels = ["U", "L"]
    col_labels = ["L", "R"]
    col_keys   = ["left_molars", "right_molars"]

    for ri, jaw in enumerate(["upper", "lower"]):
        for ci, side in enumerate(col_keys):
            zone = (jaw, side)
            dwell = hud.zone_time.get(zone, 0.0)
            cx_ = gx + ci * (cell_w + gap)
            cy_ = gy + ri * (cell_h + gap)
            if dwell >= ADA_ZONE_MIN_S:
                color = C_GREEN
            elif dwell > 0.0:
                color = C_AMBER
            else:
                color = (60, 60, 60)
            cv2.rectangle(image, (cx_, cy_), (cx_ + cell_w, cy_ + cell_h), color, -1)
            cv2.rectangle(image, (cx_, cy_), (cx_ + cell_w, cy_ + cell_h), C_GRAY, 1)
            label = f"{row_labels[ri]}{col_labels[ci]}"
            ts    = f"{dwell:.0f}s" if dwell > 0 else "--"
            _put(image, label, (cx_ + 2, cy_ + 12), scale=0.35, color=C_WHITE)
            _put(image, ts,    (cx_ + 2, cy_ + 21), scale=0.3,  color=C_WHITE)

    # --- Motion badge (bottom-left) ---
    motion_counts = hud.motion_counts
    dominant = max(motion_counts, key=motion_counts.get) if motion_counts else "none"
    badge_color = C_RED if dominant == "horizontal_scrub" else C_GREEN
    _put(image, f"Motion: {dominant}", (10, h - 40), scale=0.5, color=badge_color)
    if hud.timer_paused and hud.pause_reason:
        _put(image, hud.pause_reason[:72], (10, h - 62), scale=0.48, color=C_AMBER)

    # --- Fault alert (bottom, fades after 5 s) ---
    if hud.latest_fault and hud.latest_fault_age < 7.0:
        alpha = max(0.0, 1.0 - (hud.latest_fault_age / 7.0))
        overlay = image.copy()
        cv2.rectangle(overlay, (0, h - 32), (w, h), (0, 0, 180), -1)
        image = cv2.addWeighted(overlay, alpha * 0.6, image, 1 - alpha * 0.6, 0)
        msg = hud.latest_fault[:80]   # truncate for safety
        _put(image, msg, (8, h - 10), scale=0.45, color=C_WHITE, thickness=1)

    return image


# ---------------------------------------------------------------------------
# 2.  Separate dashboard window
# ---------------------------------------------------------------------------
DASH_W, DASH_H = 480, 560

def draw_dashboard(hud: HUDState) -> np.ndarray:
    """
    Returns a new BGR image (DASH_W × DASH_H) for cv2.imshow("Dashboard", ...).
    Call every frame and imshow the result.
    """
    img = np.full((DASH_H, DASH_W, 3), 28, dtype=np.uint8)

    y = 18
    _put(img, "Brushing quality monitor", (12, y), scale=0.65, color=C_WHITE)
    y += 28
    if hud.timer_paused and hud.pause_reason:
        _put(img, f"Timer paused — {hud.pause_reason}", (12, y), scale=0.48, color=C_AMBER)
        y += 22

    # --- Total timer bar ---
    frac   = min(hud.elapsed_s / ADA_TOTAL_MIN_S, 1.0)
    bar_fg = C_GREEN if frac >= 1.0 else (C_AMBER if frac > 0.5 else C_RED)
    _put(img, "Total time", (12, y), scale=0.5, color=C_GRAY)
    mins = int(hud.elapsed_s) // 60
    secs = int(hud.elapsed_s) % 60
    _put(img, f"{mins}:{secs:02d} / 2:00", (350, y), scale=0.5,
         color=C_GREEN if frac >= 1.0 else C_WHITE)
    y += 6
    _bar(img, 12, y, DASH_W - 24, 12, frac, fg=bar_fg)
    y += 24

    # --- Per-zone bars ---
    _put(img, f"Zone coverage  (target: {int(ADA_ZONE_MIN_S)} s each)", (12, y), scale=0.45, color=C_GRAY)
    y += 14

    zone_display = [
        ("upper", "left_molars",  "Upper left molars"),
        ("upper", "right_molars", "Upper right molars"),
        ("lower", "left_molars",  "Lower left molars"),
        ("lower", "right_molars", "Lower right molars"),
    ]
    for jaw, side, label in zone_display:
        dwell   = hud.zone_time.get((jaw, side), 0.0)
        frac_z  = min(dwell / ADA_ZONE_MIN_S, 1.0)
        z_color = C_GREEN if frac_z >= 1.0 else (C_AMBER if dwell > 0 else (60, 60, 60))
        _put(img, label, (12, y + 10), scale=0.42, color=C_WHITE)
        _put(img, f"{dwell:.1f}s", (DASH_W - 52, y + 10), scale=0.42,
             color=z_color)
        _bar(img, 12, y + 14, DASH_W - 24, 8, frac_z, fg=z_color)
        y += 30

    y += 4
    cv2.line(img, (12, y), (DASH_W - 12, y), (60, 60, 60), 1)
    y += 12

    # --- Motion breakdown ---
    _put(img, "Motion breakdown", (12, y), scale=0.45, color=C_GRAY)
    y += 14

    mc = hud.motion_counts
    total_frames = max(sum(mc.values()), 1)
    motion_order = [
        ("circular",          "Circular",           C_GREEN),
        ("vertical_stroke",   "Vertical stroke",    C_TEAL),
        ("horizontal_scrub",  "Horizontal scrub",   C_RED),
        ("mixed",             "Mixed",              C_AMBER),
        ("stationary",        "Stationary",         C_GRAY),
    ]
    for key, label, color in motion_order:
        count = mc.get(key, 0)
        if count == 0:
            continue
        frac_m = count / total_frames
        _put(img, f"{label}", (12, y + 10), scale=0.42, color=C_WHITE)
        _put(img, f"{frac_m*100:.0f}%", (DASH_W - 52, y + 10), scale=0.42,
             color=color)
        _bar(img, 12, y + 14, DASH_W - 24, 8, frac_m, fg=color)
        y += 26

    y += 8
    cv2.line(img, (12, y), (DASH_W - 12, y), (60, 60, 60), 1)
    y += 14

    # --- ADA pass/fail badges ---
    total_ok  = hud.elapsed_s >= ADA_TOTAL_MIN_S
    zones_ok  = len(hud.zones_complete) == 6
    scrub_frac = mc.get("horizontal_scrub", 0) / total_frames
    motion_ok = scrub_frac < 0.3

    badges = [
        (total_ok,  "2 min target"),
        (zones_ok,  "All zones covered"),
        (motion_ok, "Technique OK"),
    ]
    bx = 12
    for ok, label in badges:
        color = C_GREEN if ok else C_RED
        marker = "PASS" if ok else "FAIL"
        cv2.rectangle(img, (bx, y), (bx + 140, y + 22), (50, 50, 50), -1)
        cv2.rectangle(img, (bx, y), (bx + 140, y + 22), color, 1)
        _put(img, f"{marker}  {label}", (bx + 4, y + 14), scale=0.38, color=color)
        bx += 152

    y += 32

    # --- Latest fault ---
    if hud.latest_fault and hud.latest_fault_age < 10.0:
        cv2.rectangle(img, (8, y), (DASH_W - 8, y + 40), (0, 0, 100), -1)
        cv2.rectangle(img, (8, y), (DASH_W - 8, y + 40), C_RED, 1)
        _put(img, "Tip:", (14, y + 14), scale=0.42, color=C_AMBER)
        # Word-wrap crudely at ~55 chars
        msg = hud.latest_fault
        line1 = msg[:58]
        line2 = msg[58:116]
        _put(img, line1, (14, y + 28), scale=0.38, color=C_WHITE)
        if line2:
            _put(img, line2, (14, y + 40), scale=0.38, color=C_WHITE)

    return img


# ---------------------------------------------------------------------------
# 2b. Single-image composed view for Pi framebuffer (camera + sidebar)
# ---------------------------------------------------------------------------
SIDEBAR_W = 360

def compose_pi_frame(
    camera_img: np.ndarray,
    hud: HUDState,
    stage_ema_ms: Dict[str, float],
    fps: float,
    gate_state: str,
    grabber_stats: Tuple[int, int, int] = (0, 0, 0),
    brush_ok: bool = False,
    grip_conf: float = 0.0,
) -> np.ndarray:
    """Compose camera frame + right-hand stats sidebar into one image."""
    ch, cw = camera_img.shape[:2]
    sb_h = max(ch, 280)
    canvas = np.full((sb_h, cw + SIDEBAR_W, 3), 22, dtype=np.uint8)

    # Camera on the left, vertically centered if sidebar taller
    y_off = (sb_h - ch) // 2
    canvas[y_off:y_off + ch, :cw] = camera_img
    # Vertical divider
    cv2.line(canvas, (cw, 0), (cw, sb_h), (55, 55, 55), 1)

    # Sidebar
    sx = cw + 10
    sw = SIDEBAR_W - 20
    y = 18

    # Header: time + FPS + state
    mins = int(hud.elapsed_s) // 60
    secs = int(hud.elapsed_s) % 60
    total_frac = min(hud.elapsed_s / ADA_TOTAL_MIN_S, 1.0)
    time_color = C_GREEN if total_frac >= 1.0 else (C_AMBER if total_frac > 0.5 else C_WHITE)
    _put(canvas, f"{mins}:{secs:02d} / 2:00", (sx, y), scale=0.6, color=time_color, thickness=1)
    _put(canvas, f"{fps:4.1f} fps", (sx + sw - 80, y), scale=0.5, color=C_WHITE)
    y += 8
    _bar(canvas, sx, y, sw, 6, total_frac,
         fg=C_GREEN if total_frac >= 1.0 else (C_AMBER if total_frac > 0.5 else C_RED))
    y += 16

    state_color = C_GREEN if gate_state == "TRACKING" else C_AMBER
    _put(canvas, f"State: {gate_state}", (sx, y), scale=0.45, color=state_color)
    brush_txt = "brush OK" if brush_ok else "no brush"
    _put(canvas, brush_txt, (sx + sw - 90, y), scale=0.4,
         color=C_GREEN if brush_ok else C_GRAY)
    y += 18
    if hud.timer_paused and hud.pause_reason:
        _put(canvas, f"paused — {hud.pause_reason[:28]}", (sx, y), scale=0.38, color=C_AMBER)
        y += 14

    # Zone grid (2 cols x 2 rows)
    _put(canvas, f"Zones ({int(ADA_ZONE_MIN_S)}s each)", (sx, y), scale=0.4, color=C_GRAY)
    y += 6
    cell_w = (sw - 6) // 2
    cell_h = 36
    gap = 6
    row_labels = ["U", "L"]
    col_labels = [("left_molars", "L"), ("right_molars", "R")]
    for ri, jaw in enumerate(["upper", "lower"]):
        for ci, (side, cl) in enumerate(col_labels):
            dwell = hud.zone_time.get((jaw, side), 0.0)
            cx_ = sx + ci * (cell_w + gap)
            cy_ = y + ri * (cell_h + gap)
            if dwell >= ADA_ZONE_MIN_S:
                color = C_GREEN
            elif dwell > 0:
                color = C_AMBER
            else:
                color = (50, 50, 50)
            cv2.rectangle(canvas, (cx_, cy_), (cx_ + cell_w, cy_ + cell_h), color, -1)
            cv2.rectangle(canvas, (cx_, cy_), (cx_ + cell_w, cy_ + cell_h), C_GRAY, 1)
            lbl = f"{row_labels[ri]}{cl}"
            _put(canvas, lbl, (cx_ + 4, cy_ + 14), scale=0.45, color=C_WHITE)
            _put(canvas, f"{dwell:.0f}s", (cx_ + 4, cy_ + 30), scale=0.4, color=C_WHITE)
    y += 2 * (cell_h + gap) + 4

    # Motion breakdown (top 2)
    mc = hud.motion_counts
    total_m = max(sum(mc.values()), 1)
    top = sorted(mc.items(), key=lambda kv: -kv[1])[:2]
    for label, count in top:
        frac = count / total_m
        color = C_RED if label == "horizontal_scrub" else (C_GREEN if label == "circular" else C_TEAL)
        _put(canvas, f"{label[:14]}", (sx, y + 10), scale=0.38, color=C_WHITE)
        _put(canvas, f"{frac * 100:.0f}%", (sx + sw - 44, y + 10), scale=0.38, color=color)
        _bar(canvas, sx, y + 14, sw, 5, frac, fg=color)
        y += 22
    _put(canvas, f"Grip: {grip_conf:.2f}", (sx, y + 10), scale=0.4, color=C_WHITE)
    y += 16

    cv2.line(canvas, (sx, y), (sx + sw, y), (55, 55, 55), 1)
    y += 12

    # Perf (per-stage EMA + grabber drops)
    _put(canvas, "Perf (ema ms)", (sx, y), scale=0.4, color=C_GRAY)
    y += 14
    order = ["cnn", "palm", "lm", "cls", "disp"]
    col1 = [k for k in order if k in stage_ema_ms]
    col2 = [k for k in stage_ema_ms if k not in order]
    line_keys = col1 + col2
    for i in range(0, len(line_keys), 2):
        pair = line_keys[i:i + 2]
        parts = []
        for k in pair:
            parts.append(f"{k}:{stage_ema_ms[k]:5.1f}")
        _put(canvas, "   ".join(parts), (sx, y), scale=0.38, color=C_WHITE)
        y += 13
    prod, dropped, fails = grabber_stats
    if prod > 0:
        drop_pct = dropped / prod * 100.0
        _put(canvas, f"cap: prod={prod}  drop={dropped} ({drop_pct:.0f}%)",
             (sx, y), scale=0.35, color=C_GRAY)
        y += 13

    # Latest fault (short)
    if hud.latest_fault and hud.latest_fault_age < 7.0:
        cv2.rectangle(canvas, (sx - 4, y), (sx + sw + 4, y + 26), (0, 0, 90), -1)
        _put(canvas, hud.latest_fault[:36], (sx, y + 12), scale=0.36, color=C_WHITE)
        y += 28

    return canvas


# ---------------------------------------------------------------------------
# 3.  End-of-session report image
# ---------------------------------------------------------------------------
def make_report_image(report: dict) -> np.ndarray:
    """
    640×520 BGR summary card.  Show with cv2.imshow or write with cv2.imwrite.
    """
    W, H = 640, 520
    img = np.full((H, W, 3), 20, dtype=np.uint8)

    y = 24
    result_color = C_GREEN if report.get("overall_pass") else C_RED
    result_text  = "PASS — great brushing!" if report.get("overall_pass") else "NEEDS IMPROVEMENT"
    _put(img, result_text, (W // 2 - 120, y), scale=0.8, color=result_color, thickness=2)
    y += 36

    _put(img, f"Session: {report.get('session_date','')}", (12, y), scale=0.42, color=C_GRAY)
    y += 20

    total_s = report.get("total_duration_s", 0)
    mins    = int(total_s) // 60
    secs    = int(total_s) % 60
    total_c = C_GREEN if report.get("ada_total_met") else C_RED
    _put(img, f"Total time:  {mins}:{secs:02d}  (target 2:00)", (12, y), scale=0.5, color=total_c)
    y += 24

    _put(img, f"Dominant motion:  {report.get('dominant_motion','—')}", (12, y), scale=0.5,
         color=C_GREEN if report.get("technique_ok") else C_RED)
    y += 24

    scrub_pct = report.get("scrub_ratio", 0) * 100
    _put(img, f"Horizontal scrub:  {scrub_pct:.0f}%  (target < 30%)", (12, y), scale=0.5,
         color=C_GREEN if scrub_pct < 30 else C_RED)
    y += 30

    cv2.line(img, (12, y), (W - 12, y), (60, 60, 60), 1)
    y += 14

    _put(img, "Zone results", (12, y), scale=0.5, color=C_GRAY)
    y += 16

    zones = report.get("zones", {})
    col_w = (W - 24) // 3
    zi = 0
    for key, zdata in zones.items():
        col  = zi % 3
        row  = zi // 3
        x0   = 12 + col * col_w
        y0   = y + row * 54
        ok   = zdata.get("met_target", False)
        tc   = zdata.get("technique_ok", True)
        dwell = zdata.get("dwell_s", 0.0)
        label = key.replace("_", " ")
        border_c = C_GREEN if ok else C_RED
        cv2.rectangle(img, (x0, y0), (x0 + col_w - 8, y0 + 48), (40, 40, 40), -1)
        cv2.rectangle(img, (x0, y0), (x0 + col_w - 8, y0 + 48), border_c, 1)
        _put(img, label,           (x0 + 4, y0 + 14), scale=0.38, color=C_WHITE)
        _put(img, f"{dwell:.1f} s",(x0 + 4, y0 + 28), scale=0.42,
             color=C_GREEN if ok else C_AMBER)
        motion_txt = zdata.get("dominant_motion", "—")[:14]
        mc_color = C_RED if motion_txt == "horizontal_scr" else C_TEAL
        _put(img, motion_txt,      (x0 + 4, y0 + 42), scale=0.35, color=mc_color)
        zi += 1

    y += 120

    cv2.line(img, (12, y), (W - 12, y), (60, 60, 60), 1)
    y += 14

    faults = report.get("faults", [])
    _put(img, f"Logged faults: {len(faults)}", (12, y), scale=0.45, color=C_GRAY)
    y += 16
    for f in faults[:6]:   # show up to 6
        ts  = f.get("timestamp", 0)
        msg = f.get("message", "")[:72]
        _put(img, f"  [{ts:5.1f}s] {msg}", (12, y), scale=0.35, color=C_AMBER)
        y += 16

    return img
