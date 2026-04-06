"""
MD5-based deduplication of images; keep one copy and its annotation.
"""
import hashlib
import shutil
from pathlib import Path
import argparse


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description="Deduplicate images by MD5")
    p.add_argument("--images", type=str, required=True, help="Directory of images")
    p.add_argument("--annotations", type=str, required=True, help="Directory of labels (.txt)")
    p.add_argument("--output", type=str, required=True, help="Output dir: output/images, output/labels")
    args = p.parse_args()
    img_dir = Path(args.images)
    ann_dir = Path(args.annotations)
    out_img = Path(args.output) / "images"
    out_ann = Path(args.output) / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)
    seen = {}
    duplicates = 0
    added = 0
    for ext in ("*.jpg", "*.png", "*.jpeg"):
        for img_path in img_dir.glob(ext):
            ann_path = ann_dir / f"{img_path.stem}.txt"
            if not ann_path.exists():
                continue
            h = file_hash(img_path)
            if h in seen:
                duplicates += 1
                continue
            seen[h] = img_path.stem
            shutil.copy(img_path, out_img / img_path.name)
            shutil.copy(ann_path, out_ann / ann_path.name)
            added += 1
    print(f"Unique: {added}, Duplicates removed: {duplicates}, Output: {args.output}")


if __name__ == "__main__":
    main()
