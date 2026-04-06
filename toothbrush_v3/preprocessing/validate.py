"""
Annotation validation: missing files, bbox in [0,1], point annotations, corrupted files.
Report-only unless --fix (then write corrected labels to --output).
"""
from pathlib import Path
import argparse

MIN_EPS = 1e-5


def validate_file(ann_path):
    stats = {"lines": 0, "valid_bbox": 0, "point_neg": 0, "out_of_range": 0, "invalid": 0}
    fixed = []
    with open(ann_path) as f:
        for line in f:
            parts = line.strip().split()
            stats["lines"] += 1
            if len(parts) < 5:
                stats["invalid"] += 1
                continue
            try:
                cid = int(parts[0])
                x, y, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except (ValueError, IndexError):
                stats["invalid"] += 1
                continue
            if w < MIN_EPS and h < MIN_EPS:
                stats["point_neg"] += 1
                fixed.append((cid, 0.5, 0.5, 0.0, 0.0))
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                stats["out_of_range"] += 1
                x = max(0, min(1, x))
                y = max(0, min(1, y))
                w = max(MIN_EPS, min(1, w))
                h = max(MIN_EPS, min(1, h))
            fixed.append((cid, x, y, w, h))
            stats["valid_bbox"] += 1
    return stats, fixed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--output", type=str, default=None, help="If set with --fix, write fixed labels here")
    p.add_argument("--fix", action="store_true", help="Write fixed annotations to --output")
    args = p.parse_args()
    img_dir = Path(args.images)
    ann_dir = Path(args.annotations)
    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
    total_images = 0
    with_ann = 0
    total_valid_bbox = 0
    total_point = 0
    total_errors = 0
    out_ann = (Path(args.output) / "labels") if (args.fix and args.output) else None
    if out_ann is not None:
        out_ann.mkdir(parents=True, exist_ok=True)
    for img_path in images:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        total_images += 1
        if not ann_path.exists():
            continue
        with_ann += 1
        stats, fixed = validate_file(ann_path)
        total_valid_bbox += stats["valid_bbox"]
        total_point += stats["point_neg"]
        total_errors += stats["out_of_range"] + stats["invalid"]
        if args.fix and out_ann and fixed:
            with open(out_ann / ann_path.name, "w") as f:
                for row in fixed:
                    f.write(f"{row[0]} {row[1]:.6f} {row[2]:.6f} {row[3]:.6f} {row[4]:.6f}\n")
    print(f"Total images: {total_images}")
    print(f"With annotations: {with_ann}")
    print(f"Valid bboxes: {total_valid_bbox}")
    print(f"Point annotations (negatives): {total_point}")
    print(f"Errors: {total_errors}")
    if args.fix and args.output:
        print(f"Fixed labels written to {args.output}")


if __name__ == "__main__":
    main()
