"""
Extract frames from labeled videos into positive/negative folders.

Assumes video filenames encode the label:
- positive*.mp4 → toothbrushing present
- negative*.mp4 → no toothbrushing

Usage:
  python3 preprocessing/extract_frames_labeled.py \
    --videos_dir data \
    --output_dir data/frames \
    --fps 5

This will create:
  data/frames/positive/*.jpg
  data/frames/negative/*.jpg
"""
import argparse
from pathlib import Path

import cv2


def extract_from_video(video_path, output_dir, fps=5):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    interval = max(1, int(video_fps / fps))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    count = 0
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % interval == 0:
            out_path = output_dir / f"{stem}_frame_{count:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            count += 1
        idx += 1
    cap.release()
    return count


def main():
    p = argparse.ArgumentParser(description="Extract frames from labeled videos into positive/negative folders")
    p.add_argument(
        "--videos_dir",
        type=str,
        required=True,
        help="Directory containing positive*.mp4 and negative*.mp4 videos",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output root directory; positive/ and negative/ subfolders will be created here",
    )
    p.add_argument("--fps", type=float, default=5.0, help="Approximate frames per second to extract")
    args = p.parse_args()

    videos_dir = Path(args.videos_dir)
    out_root = Path(args.output_dir)
    out_pos = out_root / "positive"
    out_neg = out_root / "negative"
    out_pos.mkdir(parents=True, exist_ok=True)
    out_neg.mkdir(parents=True, exist_ok=True)

    positive_videos = sorted(list(videos_dir.glob("positive*.mp4")))
    negative_videos = sorted(list(videos_dir.glob("negative*.mp4")))

    if not positive_videos and not negative_videos:
        print(f"No positive*.mp4 or negative*.mp4 videos found in {videos_dir}")
        return 1

    total_pos = 0
    total_neg = 0

    for v in positive_videos:
        n = extract_from_video(v, out_pos, fps=args.fps)
        total_pos += n
        print(f"  {v.name}: {n} frames -> positive")

    for v in negative_videos:
        n = extract_from_video(v, out_neg, fps=args.fps)
        total_neg += n
        print(f"  {v.name}: {n} frames -> negative")

    print(f"Done. Positive frames: {total_pos}, Negative frames: {total_neg}")
    print(f"Output root: {out_root}")
    return 0


if __name__ == "__main__":
    exit(main())

