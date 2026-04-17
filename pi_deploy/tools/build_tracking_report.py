#!/usr/bin/env python3
"""
Build a comprehensive Word document describing the 4-zone toothbrush
tracking pipeline in pi_deploy/.  Generates all illustrations inline
(matplotlib) and embeds them into the .docx.

Output: pi_deploy/docs/tracking_report.docx
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT     = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
IMG_DIR  = DOCS_DIR / "_figs"
DOCX_OUT = DOCS_DIR / "tracking_report.docx"

DOCS_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================================
# Figure 1 — MediaPipe hand landmarks with knuckle line highlighted
# =========================================================================
def fig_hand_landmarks() -> Path:
    # Canonical 2-D layout of the 21 MediaPipe landmarks (schematic, not data).
    pts = {
        0:  (0.50, 0.95),           # wrist
        1:  (0.30, 0.78), 2: (0.18, 0.66), 3: (0.10, 0.55), 4: (0.04, 0.46),   # thumb
        5:  (0.40, 0.60), 6: (0.38, 0.42), 7: (0.37, 0.28), 8: (0.36, 0.15),   # index
        9:  (0.50, 0.55), 10:(0.50, 0.34), 11:(0.50, 0.18), 12:(0.50, 0.05),   # middle
        13: (0.60, 0.58), 14:(0.62, 0.38), 15:(0.64, 0.22), 16:(0.66, 0.08),   # ring
        17: (0.70, 0.65), 18:(0.74, 0.48), 19:(0.78, 0.34), 20:(0.82, 0.22),   # pinky
    }
    chains = [
        [0, 1, 2, 3, 4],
        [0, 5, 6, 7, 8],
        [0, 9, 10, 11, 12],
        [0, 13, 14, 15, 16],
        [0, 17, 18, 19, 20],
        [5, 9, 13, 17],                # knuckle span
    ]

    fig, ax = plt.subplots(figsize=(5.5, 6.0))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(1.05, -0.05)           # invert so y-down matches image coords
    ax.set_aspect("equal")
    ax.axis("off")

    for chain in chains[:-1]:
        xs = [pts[i][0] for i in chain]
        ys = [pts[i][1] for i in chain]
        ax.plot(xs, ys, color="#777", linewidth=1.5, zorder=1)

    # Highlight knuckle line (pinky MCP -> index MCP)
    p17 = pts[17]
    p5  = pts[5]
    ax.annotate(
        "", xy=p5, xytext=p17,
        arrowprops=dict(arrowstyle="->", color="#d9322f", linewidth=3),
        zorder=5,
    )
    ax.text(
        0.5 * (p5[0] + p17[0]) + 0.03,
        0.5 * (p5[1] + p17[1]) - 0.05,
        "brush-axis vector\n(pinky MCP  ->  index MCP)",
        color="#d9322f", fontsize=9, ha="left", va="bottom", fontweight="bold",
    )

    # Landmarks
    highlights = {0, 5, 9, 13, 17}
    for idx, (x, y) in pts.items():
        color = "#d9322f" if idx in highlights else "#2f6fd9"
        size  = 85 if idx in highlights else 40
        ax.scatter([x], [y], s=size, color=color, zorder=3, edgecolor="white", linewidth=1)
        ax.text(x + 0.015, y + 0.02, str(idx), fontsize=7, color="#222", zorder=4)

    # Caption boxes for key landmarks
    key_labels = {
        0:  "0  wrist",
        5:  "5  index MCP",
        9:  "9  middle MCP",
        13: "13 ring MCP",
        17: "17 pinky MCP",
    }
    for y_off, (idx, label) in enumerate(key_labels.items()):
        ax.text(
            1.02, 0.1 + y_off * 0.07, label,
            fontsize=8, color="#d9322f", fontweight="bold",
            transform=ax.transAxes,
        )

    ax.set_title("Hand landmarks (MediaPipe indexing) — MCP joints drive the classifier",
                 fontsize=10)

    out = IMG_DIR / "fig_hand_landmarks.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


# =========================================================================
# Figure 2 — Four-zone quadrant map of the brush-axis unit vector
# =========================================================================
def fig_zone_quadrants() -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(1.15, -1.15)    # invert y for screen coords
    ax.set_aspect("equal")
    ax.axis("off")

    # Axis lines
    ax.axhline(0, color="#444", linewidth=1.2)
    ax.axvline(0, color="#444", linewidth=1.2)

    # Quadrant fills (mirror-view: user-left  is screen-right)
    quadrants = [
        # (xmin, xmax, ymin, ymax, fill, label, label_pos)
        (0.0,  1.0, -1.0, 0.0, "#ffe6a8", "UPPER  LEFT\n(user's left molars,\nupper jaw)",  ( 0.5, -0.55)),
        (-1.0, 0.0, -1.0, 0.0, "#b8e0ff", "UPPER  RIGHT\n(user's right molars,\nupper jaw)", (-0.5, -0.55)),
        (0.0,  1.0,  0.0, 1.0, "#c8f0c8", "LOWER  LEFT\n(user's left molars,\nlower jaw)",   ( 0.5,  0.55)),
        (-1.0, 0.0,  0.0, 1.0, "#f2c8e8", "LOWER  RIGHT\n(user's right molars,\nlower jaw)", (-0.5,  0.55)),
    ]
    for x0, x1, y0, y1, c, lbl, pos in quadrants:
        ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                        facecolor=c, alpha=0.75, edgecolor="#555"))
        ax.text(pos[0], pos[1], lbl, ha="center", va="center",
                fontsize=9, fontweight="bold", color="#111")

    # Axis labels
    ax.text(1.07, 0.0, "ax\n(screen x of knuckle vector)", ha="left",  va="center", fontsize=8)
    ax.text(0.0, -1.08, "ay < 0  ->  brush points UP", ha="center", va="bottom", fontsize=8, color="#b04020")
    ax.text(0.0,  1.08, "ay > 0  ->  brush points DOWN", ha="center", va="top", fontsize=8, color="#206080")

    # Example brush-axis vectors
    examples = [
        ( 0.75, -0.35, "#b04020"),
        (-0.75, -0.35, "#206080"),
        ( 0.75,  0.35, "#206080"),
        (-0.75,  0.35, "#b04020"),
    ]
    for ex, ey, col in examples:
        ax.annotate("", xy=(ex, ey), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=col, linewidth=2.0))

    ax.set_title("Zone quadrants in brush-axis space  (mirror-view camera)",
                 fontsize=11)

    out = IMG_DIR / "fig_zone_quadrants.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


# =========================================================================
# Figure 3 — Pipeline block diagram
# =========================================================================
def fig_pipeline() -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 28)
    ax.axis("off")

    boxes = [
        ( 2, 14, 14, 6,  "Camera\n(VideoCapture)",      "#cfe2f3"),
        (18, 14, 14, 6,  "Toothbrush CNN\n(brush-gate)", "#fff2cc"),
        (34, 14, 14, 6,  "Palm detection\n(ONNX)",      "#d9ead3"),
        (50, 14, 14, 6,  "Hand landmark\n(ONNX, 21 pts)", "#d9ead3"),
        (66, 14, 14, 6,  "classify_tooth_zone()\n(pinky MCP - > index MCP)", "#f4cccc"),
        (82, 14, 16, 6,  "zone_histories\n(Counter smoothing, 30f)\n->\nBrushingSession", "#d5a6bd"),
    ]
    for x, y, w, h, label, color in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                                             boxstyle="round,pad=0.3",
                                             facecolor=color, edgecolor="#333"))
        ax.text(x + w / 2, y + h / 2, label,
                ha="center", va="center", fontsize=8.5)

    # Arrows between boxes
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2]
        x2 = boxes[i + 1][0]
        y  = boxes[i][1] + boxes[i][3] / 2
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color="#333", linewidth=1.6))

    ax.text(50, 26, "Per-frame pipeline (pi_deploy/run.py)",
            ha="center", fontsize=11, fontweight="bold")
    ax.text(50, 2, "The classifier only runs when the brush-gate confirms a toothbrush is in frame.",
            ha="center", fontsize=8, color="#555")

    out = IMG_DIR / "fig_pipeline.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


# =========================================================================
# Figure 4 — Example: four poses and what the classifier outputs
# =========================================================================
def fig_pose_examples() -> Path:
    poses = [
        # (index_mcp xy, pinky_mcp xy, label)
        ((0.70, 0.25), (0.30, 0.55), "ax > 0, ay < 0  ->  UPPER LEFT"),
        ((0.30, 0.25), (0.70, 0.55), "ax < 0, ay < 0  ->  UPPER RIGHT"),
        ((0.70, 0.55), (0.30, 0.25), "ax > 0, ay > 0  ->  LOWER LEFT"),
        ((0.30, 0.55), (0.70, 0.25), "ax < 0, ay > 0  ->  LOWER RIGHT"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.6))
    for ax, (p5, p17, label) in zip(axes, poses):
        ax.set_xlim(0, 1); ax.set_ylim(1, 0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(mpatches.Rectangle((0.02, 0.02), 0.96, 0.96,
                                        fill=False, edgecolor="#999", linewidth=1))
        # Draw knuckle line arrow
        ax.annotate("", xy=p5, xytext=p17,
                    arrowprops=dict(arrowstyle="->", color="#d9322f", linewidth=2.5))
        ax.scatter(*p5,  s=70, color="#d9322f", zorder=3)
        ax.scatter(*p17, s=70, color="#d9322f", zorder=3)
        ax.text(p5[0],  p5[1]  - 0.04, "index MCP (5)",  fontsize=7, ha="center", color="#444")
        ax.text(p17[0], p17[1] + 0.08, "pinky MCP (17)", fontsize=7, ha="center", color="#444")
        ax.set_title(label, fontsize=9)

    fig.suptitle("Four brush poses and the zone the classifier emits",
                 fontsize=11, fontweight="bold", y=0.99)

    out = IMG_DIR / "fig_pose_examples.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


# =========================================================================
# Word document assembly
# =========================================================================
def set_cell_bg(cell, hex_color: str) -> None:
    from docx.oxml.ns import nsdecls
    from docx.oxml import parse_xml
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(r'<w:shd {} w:fill="{}"/>'.format(nsdecls("w"), hex_color))
    tc_pr.append(shd)


def add_heading(doc, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x20, 0x20, 0x20)


def add_code_block(doc, code: str, font_size: int = 9) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(code)
    run.font.name = "Consolas"
    run.font.size = Pt(font_size)
    run.font.color.rgb = RGBColor(0x1a, 0x3b, 0x6a)


def add_image(doc, path: Path, width_cm: float = 15.0) -> None:
    doc.add_picture(str(path), width=Cm(width_cm))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER


def build_doc() -> Path:
    print("[*] Generating figures ...")
    fig_hand     = fig_hand_landmarks()
    fig_quadrant = fig_zone_quadrants()
    fig_pipe     = fig_pipeline()
    fig_poses    = fig_pose_examples()

    print("[*] Assembling document ...")
    doc = Document()

    # Document-wide default font
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # ===== Title =====
    t = doc.add_heading("Toothbrush Region Tracking — 4-Zone Classifier", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("pi_deploy — Raspberry Pi Zero 2W target")
    r.italic = True
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    doc.add_paragraph()

    # ===== 1. Executive summary =====
    add_heading(doc, "1.  Executive Summary", level=1)
    doc.add_paragraph(
        "The system watches a user brushing their teeth with a webcam and "
        "continuously answers a single question: which quadrant of the mouth "
        "is the brush currently in? The four quadrants are upper-left (UL), "
        "upper-right (UR), lower-left (LL) and lower-right (LR) — defined "
        "from the user's perspective (camera is mirrored, so user-left is "
        "screen-right)."
    )
    doc.add_paragraph(
        "Per-frame zone labels feed a BrushingSession object that accumulates "
        "dwell time per zone and compares against the ADA 2-minute / "
        "balanced-coverage target. The classifier itself is stateless, O(1), "
        "and relies on only two of the 21 hand landmarks — making it suitable "
        "for the Pi Zero 2W's 512 MB / quad-A53 budget."
    )

    # ===== 2. Pipeline =====
    add_heading(doc, "2.  Pipeline Architecture", level=1)
    doc.add_paragraph(
        "Each frame travels through the chain shown in Figure 1. The zone "
        "classifier is the final stage before the session bookkeeper and "
        "fires only when the brush-gate CNN confirms a toothbrush is in "
        "frame — this prevents spurious zones during scan/idle periods."
    )
    add_image(doc, fig_pipe, width_cm=16.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Figure 1.  Per-frame pipeline (pi_deploy/run.py).")
    r.italic = True; r.font.size = Pt(9)

    # Stage table
    doc.add_paragraph()
    add_heading(doc, "2.1  Stage responsibilities", level=2)
    tbl = doc.add_table(rows=1, cols=3)
    tbl.style = "Light Grid Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    hdr[0].text = "Stage"; hdr[1].text = "Model / Method"; hdr[2].text = "Output"
    for c in hdr:
        for r2 in c.paragraphs[0].runs:
            r2.font.bold = True

    rows = [
        ("Brush-gate CNN",   "detector_v3_lowlight_160.onnx",
         "bbox + confidence (gates the rest of the pipeline)"),
        ("Palm detection",   "MediaPipe palm_detection (ONNX)",
         "rotated palm rect (cx, cy, size, angle)"),
        ("Hand landmark",    "MediaPipe hand_landmark_sparse 3x224x224 (ONNX)",
         "21 (x, y) pixel landmarks"),
        ("Zone classifier",  "classify_tooth_zone() — two-MCP dot product",
         "(jaw, side, surface) 4-zone label"),
        ("Zone smoothing",   "Counter(most_common) over 30-frame deque",
         "majority-vote stable zone for the session logger"),
        ("Session logger",   "BrushingSession — ADA-rule dwell accumulator",
         "per-zone dwell_s, faults, JSON report"),
    ]
    for a, b, c in rows:
        row = tbl.add_row().cells
        row[0].text = a; row[1].text = b; row[2].text = c

    # ===== 3. Landmarks & their role =====
    doc.add_page_break()
    add_heading(doc, "3.  Landmarks and What Each One Contributes", level=1)
    doc.add_paragraph(
        "MediaPipe's hand model emits 21 ordered landmarks per hand. Of these "
        "21, only a small subset drives any behaviour downstream. Figure 2 "
        "highlights the five that matter for zone classification, grip "
        "detection and brush-axis geometry."
    )
    add_image(doc, fig_hand, width_cm=13.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Figure 2.  MediaPipe 21-point schema. The five red dots "
                  "feed classify_tooth_zone and related heuristics.")
    r.italic = True; r.font.size = Pt(9)

    # Landmark roles table
    tbl = doc.add_table(rows=1, cols=3)
    tbl.style = "Light Grid Accent 1"
    hdr = tbl.rows[0].cells
    hdr[0].text = "Landmark"; hdr[1].text = "Index"; hdr[2].text = "Role"
    for c in hdr:
        for r2 in c.paragraphs[0].runs:
            r2.font.bold = True
    roles = [
        ("Wrist",       "0",
         "Anchor for tilt/swing angles; endpoint of the wrist-to-middle-MCP "
         "vector used by BrushingMotionClassifier."),
        ("Index MCP",   "5",
         "Head-end of the knuckle line (brush-axis vector). Drives side/jaw "
         "classification in classify_tooth_zone."),
        ("Middle MCP",  "9",
         "Primary hand-axis landmark with the wrist. Used by "
         "BrushPositionEstimator for the brush-offset perpendicular, and by "
         "compute_angles() for tilt."),
        ("Ring MCP",    "13",
         "Passive — drawn on the knuckle strip for visualisation and used "
         "as extra evidence by GripClassifier."),
        ("Pinky MCP",   "17",
         "Tail-end of the knuckle line. Paired with index MCP to form the "
         "brush-axis unit vector."),
        ("Finger tips", "4, 8, 12, 16, 20",
         "GripClassifier checks whether fingertips curl inside the "
         "MCP circle (closed fist = holding a brush)."),
    ]
    for a, b, c in roles:
        row = tbl.add_row().cells
        row[0].text = a; row[1].text = b; row[2].text = c

    # ===== 4. The 4-zone math =====
    doc.add_page_break()
    add_heading(doc, "4.  The 4-Zone Classifier — Mathematics", level=1)
    doc.add_paragraph(
        "The classifier collapses hand pose into two binary decisions. Given "
        "the two MCP landmarks (index=5, pinky=17) in image-space pixels, we "
        "compute the brush-axis unit vector:"
    )
    add_code_block(doc,
        "v       = lm[5] - lm[17]                 # (Δx, Δy) pixel vector\n"
        "|v|     = sqrt(Δx² + Δy²)                # knuckle-line length\n"
        "(ax,ay) = v / |v|                        # unit vector, |·| = 1")

    doc.add_paragraph("Then a two-line decision:")
    add_code_block(doc,
        "jaw  = 'upper'       if ay <= 0  else 'lower'           # screen y: down is +\n"
        "side = 'left_molars' if ax >= 0  else 'right_molars'    # mirror-view: right on screen = user's left")

    doc.add_paragraph(
        "That's the entire classifier. No thresholds to tune, no temporal "
        "state inside the function. All smoothing happens one layer up in "
        "run.py via a Counter on a 30-frame ring buffer."
    )

    add_heading(doc, "4.1  Why pinky → index, not wrist → middle?", level=2)
    doc.add_paragraph(
        "The wrist-to-middle-MCP vector is the hand's longitudinal axis; it "
        "describes where the forearm is pointing. The pinky-to-index knuckle "
        "line is the hand's transverse axis — parallel to a toothbrush shaft "
        "gripped in the fist. When the wrist pronates to brush the lower jaw "
        "(palm-down) the knuckle line flips 180° in image space, while the "
        "wrist-to-middle-MCP vector barely changes. Similarly, swinging the "
        "brush to the opposite side rotates the knuckle line in screen "
        "coordinates in a clean, monotonic way."
    )
    doc.add_paragraph(
        "An earlier iteration of this project used hand centroid x-position "
        "and swing-degree heuristics. Those are location-dependent — "
        "holding the brush at the right side of the frame always read as "
        "'right molars' even when the user had simply turned their head. "
        "The MCP-vector approach is intrinsic to hand orientation and "
        "invariant to where the hand sits in the frame."
    )

    add_heading(doc, "4.2  Zone map in brush-axis space", level=2)
    add_image(doc, fig_quadrant, width_cm=13.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Figure 3.  (ax, ay) unit vector space with the four zone "
                  "quadrants. Mirror-view camera: user-left is screen-right.")
    r.italic = True; r.font.size = Pt(9)

    add_heading(doc, "4.3  Four canonical poses", level=2)
    doc.add_paragraph(
        "The four poses below illustrate how each zone actually looks in "
        "landmark space. The red arrow is the pinky-MCP → index-MCP vector "
        "that classify_tooth_zone consumes; in every case the ax/ay signs "
        "determine the label uniquely."
    )
    add_image(doc, fig_poses, width_cm=17.0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Figure 4.  Pose examples. The arrow is the brush-axis "
                  "unit vector; its quadrant determines the zone.")
    r.italic = True; r.font.size = Pt(9)

    # ===== 5. Temporal smoothing =====
    doc.add_page_break()
    add_heading(doc, "5.  Temporal Smoothing and Session Bookkeeping", level=1)
    doc.add_paragraph(
        "Raw zone labels flicker near the coordinate axes (when one of ax or "
        "ay is close to 0). The pipeline handles flicker in two stages."
    )
    add_heading(doc, "5.1  Per-frame: Counter over 30-frame ring", level=2)
    add_code_block(doc,
        "zh = zone_histories.setdefault(trackid, deque(maxlen=30))\n"
        "raw_zone = classify_tooth_zone(lm_float, image_size=(cap_width, cap_height))\n"
        "zh.append(raw_zone)\n"
        "smoothed_zone = Counter(zh).most_common(1)[0][0]")
    doc.add_paragraph(
        "At 12–15 FPS this represents ~2 seconds of history — short enough "
        "to respond to a legitimate zone change, long enough to wash out "
        "single-frame boundary flips. The smoothed label is what the HUD "
        "shows and what BrushingSession.update consumes."
    )

    add_heading(doc, "5.2  Session layer: ADA rule accumulator", level=2)
    doc.add_paragraph(
        "BrushingSession maintains a per-zone dwell counter. The ADA-based "
        "thresholds are expressed as module constants:"
    )
    add_code_block(doc,
        "ADA_TOTAL_MIN_S = 120.0    # 2 minutes total\n"
        "ADA_ZONE_MIN_S  = 30.0     # 30 s per zone  (4 x 30 = 120 s balanced)\n"
        "CANONICAL_ZONES = [\n"
        "    ('upper', 'left_molars'),  ('upper', 'right_molars'),\n"
        "    ('lower', 'left_molars'),  ('lower', 'right_molars'),\n"
        "]")
    doc.add_paragraph(
        "At session end the class writes a JSON report with per-zone dwell, "
        "dominant motion, fault log and an overall pass/fail flag."
    )

    # ===== 6. Tuning notes =====
    add_heading(doc, "6.  Tuning Notes & Observed Behaviour", level=1)
    bullets = [
        ("Decision boundary at 0", "The earlier version used ±0.30 / ±0.45 "
         "thresholds with a 'neutral' / 'front' middle bucket. The 4-zone "
         "scheme collapses those into the nearest molar quadrant, so the "
         "hard 0-threshold is correct. Noise is handled by the 30-frame "
         "Counter layer, not inside the classifier."),
        ("Camera mirror", "OpenCV's cv.flip(image, 1) is applied before "
         "any model sees the frame. The side-assignment convention "
         "(screen-right -> user's left) bakes in that mirror; disabling "
         "image_flip will invert left/right."),
        ("Landmark accuracy vs. INT8", "The INT8-quantised hand-landmark "
         "model was observed to emit landmarks rotated approximately 90° "
         "from the truth in some poses; reverting to the FP32 landmark "
         "ONNX restores geometric correctness. INT8 is safe for the palm "
         "detector alone."),
        ("Degenerate poses", "When index MCP and pinky MCP collapse to "
         "the same pixel (hand facing camera dead-on, or detection "
         "failure) the classifier returns the default ('upper', "
         "'right_molars'). This only fires on truly degenerate inputs; "
         "temporal smoothing hides any single-frame default."),
        ("Zone dwell target", "Moved from 10 s per zone (6-zone baseline, "
         "60 s minimum coverage) to 30 s per zone (4-zone, 120 s "
         "coverage) — now matches the total ADA 2-minute target exactly."),
    ]
    for head, body in bullets:
        p = doc.add_paragraph(style="List Bullet")
        run = p.add_run(head + ". ")
        run.bold = True
        p.add_run(body)

    # ===== 7. Code map =====
    add_heading(doc, "7.  Code Map", level=1)
    tbl = doc.add_table(rows=1, cols=2)
    tbl.style = "Light Grid Accent 1"
    hdr = tbl.rows[0].cells
    hdr[0].text = "Responsibility"; hdr[1].text = "File"
    for c in hdr:
        for r2 in c.paragraphs[0].runs:
            r2.font.bold = True
    rows = [
        ("Zone classifier",          "pi_deploy/utils/toothbrush_tracking.py :: classify_tooth_zone"),
        ("Grip detection",           "pi_deploy/utils/toothbrush_tracking.py :: GripClassifier"),
        ("Motion label",             "pi_deploy/utils/toothbrush_tracking.py :: BrushingMotionClassifier"),
        ("Brush-axis visualisation", "pi_deploy/utils/toothbrush_tracking.py :: BrushPositionEstimator"),
        ("Zone constants / rules",   "pi_deploy/utils/brushing_session.py  :: CANONICAL_ZONES / ADA_ZONE_MIN_S"),
        ("Session logger",           "pi_deploy/utils/brushing_session.py  :: BrushingSession"),
        ("HUD overlay (2x2 grid)",   "pi_deploy/utils/hud.py               :: draw_hud, draw_dashboard"),
        ("Per-frame orchestration",  "pi_deploy/run.py                     :: main loop"),
    ]
    for a, b in rows:
        row = tbl.add_row().cells
        row[0].text = a; row[1].text = b
        for par in row[1].paragraphs:
            for r2 in par.runs:
                r2.font.name = "Consolas"
                r2.font.size = Pt(9)

    # ===== 8. Verification =====
    add_heading(doc, "8.  Verification", level=1)
    doc.add_paragraph(
        "The classifier was sanity-checked with four synthetic hand layouts, "
        "one per zone. Each synthetic hand places index MCP and pinky MCP "
        "at opposite corners of the expected (ax, ay) quadrant:"
    )
    tbl = doc.add_table(rows=1, cols=3)
    tbl.style = "Light Grid Accent 1"
    hdr = tbl.rows[0].cells
    hdr[0].text = "Input"; hdr[1].text = "(ax, ay)"; hdr[2].text = "Expected  ==  actual output"
    for c in hdr:
        for r2 in c.paragraphs[0].runs:
            r2.font.bold = True
    tests = [
        ("index=(220,100), pinky=(180,140)", "(+, -)", "('upper', 'left_molars',  'outer')"),
        ("index=(180,100), pinky=(220,140)", "(-, -)", "('upper', 'right_molars', 'outer')"),
        ("index=(220,140), pinky=(180,100)", "(+, +)", "('lower', 'left_molars',  'outer')"),
        ("index=(180,140), pinky=(220,100)", "(-, +)", "('lower', 'right_molars', 'outer')"),
    ]
    for a, b, c in tests:
        row = tbl.add_row().cells
        row[0].text = a; row[1].text = b; row[2].text = c
        for par in row[0].paragraphs + row[2].paragraphs:
            for r2 in par.runs:
                r2.font.name = "Consolas"
                r2.font.size = Pt(9)

    # ===== Appendix: exact classifier source =====
    doc.add_page_break()
    add_heading(doc, "Appendix A.  classify_tooth_zone — verbatim source", level=1)
    src = (
        "def classify_tooth_zone(landmarks, image_size=None):\n"
        "    lm = as_xyz(landmarks)\n"
        "    idx_mcp = lm[5,  :2]        # index MCP\n"
        "    pin_mcp = lm[17, :2]        # pinky MCP\n"
        "\n"
        "    knuckle_vec = idx_mcp - pin_mcp\n"
        "    knuckle_len = float(np.linalg.norm(knuckle_vec))\n"
        "    if knuckle_len < 1e-3:\n"
        "        return 'upper', 'right_molars', 'outer'\n"
        "\n"
        "    ax = float(knuckle_vec[0]) / knuckle_len\n"
        "    ay = float(knuckle_vec[1]) / knuckle_len\n"
        "\n"
        "    jaw  = 'upper'       if ay <= 0.0 else 'lower'\n"
        "    side = 'left_molars' if ax >= 0.0 else 'right_molars'\n"
        "    return jaw, side, 'outer'\n"
    )
    add_code_block(doc, src)

    doc.save(str(DOCX_OUT))
    print(f"[+] Wrote {DOCX_OUT}")
    return DOCX_OUT


if __name__ == "__main__":
    build_doc()
