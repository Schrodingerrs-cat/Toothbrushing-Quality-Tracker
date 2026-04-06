"""
Extract frames from video for annotation.
Usage: --video PATH (or --videos DIR) --output DIR [--fps 5]
"""
import cv2
from pathlib import Path
import argparse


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
    p = argparse.ArgumentParser(description="Extract frames from video(s)")
    p.add_argument("--video", type=str, default=None, help="Single video file")
    p.add_argument("--videos", type=str, default=None, help="Directory of videos")
    p.add_argument("--output", type=str, required=True, help="Output directory for frames")
    p.add_argument("--fps", type=float, default=5, help="Frames per second to extract")
    args = p.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.video:
        total = extract_from_video(args.video, output_dir, args.fps)
        print(f"Extracted {total} frames from {args.video}")
    elif args.videos:
        videos = list(Path(args.videos).glob("*.mp4")) + list(Path(args.videos).glob("*.avi")) + list(Path(args.videos).glob("*.mov"))
        total = 0
        for v in videos:
            n = extract_from_video(v, output_dir, args.fps)
            total += n
            print(f"  {v.name}: {n} frames")
        print(f"Total: {total} frames -> {output_dir}")
    else:
        print("Use --video PATH or --videos DIR")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
