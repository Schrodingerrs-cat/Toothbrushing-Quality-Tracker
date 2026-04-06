"""
Split frames into train/val by VIDEO (not by frame).

All frames from the same source video go to the same split. This avoids
train/val leakage and gives a realistic validation metric (unseen videos).

Expects frame filenames like: positive1_frame_00000.jpg, negative12_frame_00005.jpg
Video key = stem before "_frame" (e.g. positive1, negative12).

Usage:
  python3 preprocessing/split_by_video.py \
    --frames_dir data/frames \
    --output_dir data \
    --train_ratio 0.8
"""
import argparse
import random
import shutil
from pathlib import Path
from collections import defaultdict


def video_key_from_stem(stem: str) -> str:
    """e.g. positive1_frame_00000 -> positive1; negative12_frame_00005 -> negative12."""
    if "_frame_" in stem:
        return stem.split("_frame_")[0]
    return stem


def main():
    p = argparse.ArgumentParser(description="Split frames by video (all frames of a video in same split)")
    p.add_argument("--frames_dir", type=str, required=True, help="Root with positive/ and negative/ subdirs")
    p.add_argument("--output_dir", type=str, required=True, help="Output root; creates frames_train/ and frames_val/")
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed)

    frames_root = Path(args.frames_dir)
    out_root = Path(args.output_dir)
    out_train = out_root / "frames_train"
    out_val = out_root / "frames_val"
    for split in (out_train, out_val):
        (split / "positive").mkdir(parents=True, exist_ok=True)
        (split / "negative").mkdir(parents=True, exist_ok=True)

    # Group (class_dir, path) by video key
    groups = defaultdict(list)  # video_key -> [(label_dir, path), ...]
    for label_dir in ("positive", "negative"):
        src = frames_root / label_dir
        if not src.exists():
            continue
        for ext in ("*.jpg", "*.png", "*.jpeg"):
            for path in src.glob(ext):
                key = video_key_from_stem(path.stem)
                groups[key].append((label_dir, path))

    video_keys = list(groups.keys())
    random.shuffle(video_keys)
    n_train = max(1, int(len(video_keys) * args.train_ratio))
    train_keys = set(video_keys[:n_train])
    val_keys = set(video_keys[n_train:])

    for key, items in groups.items():
        dest_split = "frames_train" if key in train_keys else "frames_val"
        for label_dir, path in items:
            dest_dir = out_root / dest_split / label_dir
            shutil.copy2(path, dest_dir / path.name)

    n_train_frames = sum(len(groups[k]) for k in train_keys)
    n_val_frames = sum(len(groups[k]) for k in val_keys)
    print(f"Split by video -> {out_train} ({len(train_keys)} videos, {n_train_frames} frames)")
    print(f"                -> {out_val} ({len(val_keys)} videos, {n_val_frames} frames)")


if __name__ == "__main__":
    main()
