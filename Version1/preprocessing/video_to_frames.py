"""
Extract frames from videos with intelligent sampling.
Avoids extracting nearly-identical consecutive frames.
"""

import cv2
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
import argparse


class VideoFrameExtractor:
    def __init__(
        self,
        video_dir,
        output_dir,
        sample_rate='smart',  # 'smart', 'uniform', or int (fps)
        min_motion_threshold=5.0,
        max_frames_per_video=500,
        frame_size=(640, 480),
    ):
        """
        Args:
            video_dir: Directory containing video files
            output_dir: Where to save extracted frames
            sample_rate: 
                - 'smart': Only save frames with significant motion
                - 'uniform': Sample evenly throughout video
                - int: Extract every N frames
            min_motion_threshold: Minimum motion magnitude for 'smart' mode
            max_frames_per_video: Cap frames per video to avoid imbalance
            frame_size: Resize frames to this size
        """
        self.video_dir = Path(video_dir)
        self.output_dir = Path(output_dir)
        self.sample_rate = sample_rate
        self.motion_threshold = min_motion_threshold
        self.max_frames = max_frames_per_video
        self.frame_size = frame_size
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def extract_all_videos(self):
        """Process all videos in video_dir"""
        video_files = list(self.video_dir.glob('*.mp4')) + \
                      list(self.video_dir.glob('*.avi')) + \
                      list(self.video_dir.glob('*.mov'))
        
        if not video_files:
            raise ValueError(f"No videos found in {self.video_dir}")
        
        print(f"Found {len(video_files)} videos")
        
        total_frames = 0
        for video_path in video_files:
            frames = self.extract_from_video(video_path)
            total_frames += frames
            print(f"  → Extracted {frames} frames from {video_path.name}")
        
        print(f"\nTotal frames extracted: {total_frames}")
        print(f"Saved to: {self.output_dir}")
        
        return total_frames
    
    def extract_from_video(self, video_path):
        """Extract frames from a single video"""
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"ERROR: Could not open {video_path}")
            return 0
        
        total_frames_in_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        video_name = video_path.stem
        
        if self.sample_rate == 'smart':
            saved = self._extract_smart(cap, video_name, total_frames_in_video)
        elif self.sample_rate == 'uniform':
            saved = self._extract_uniform(cap, video_name, total_frames_in_video)
        else:
            saved = self._extract_fixed_rate(cap, video_name, self.sample_rate)
        
        cap.release()
        return saved
    
    def _extract_smart(self, cap, video_name, total_frames):
        """Extract frames only when significant motion detected"""
        prev_gray = None
        saved_count = 0
        frame_idx = 0
        
        pbar = tqdm(total=min(total_frames, self.max_frames), desc=video_name)
        
        while saved_count < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, self.frame_size)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_gray is not None:
                # Compute motion
                diff = cv2.absdiff(prev_gray, gray)
                motion_score = np.mean(diff)
                
                if motion_score > self.motion_threshold:
                    # Significant motion detected - save frame
                    output_path = self.output_dir / f"{video_name}_frame_{saved_count:05d}.jpg"
                    cv2.imwrite(str(output_path), frame)
                    saved_count += 1
                    pbar.update(1)
            
            prev_gray = gray
            frame_idx += 1
        
        pbar.close()
        return saved_count
    
    def _extract_uniform(self, cap, video_name, total_frames):
        """Extract frames uniformly across video"""
        if total_frames == 0:
            return 0
        
        step = max(1, total_frames // self.max_frames)
        saved_count = 0
        
        pbar = tqdm(total=self.max_frames, desc=video_name)
        
        for i in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame = cv2.resize(frame, self.frame_size)
            output_path = self.output_dir / f"{video_name}_frame_{saved_count:05d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_count += 1
            pbar.update(1)
            
            if saved_count >= self.max_frames:
                break
        
        pbar.close()
        return saved_count
    
    def _extract_fixed_rate(self, cap, video_name, every_n_frames):
        """Extract every N-th frame"""
        saved_count = 0
        frame_idx = 0
        
        while saved_count < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % every_n_frames == 0:
                frame = cv2.resize(frame, self.frame_size)
                output_path = self.output_dir / f"{video_name}_frame_{saved_count:05d}.jpg"
                cv2.imwrite(str(output_path), frame)
                saved_count += 1
            
            frame_idx += 1
        
        return saved_count


def main():
    parser = argparse.ArgumentParser(description='Extract frames from videos')
    parser.add_argument('--video_dir', type=str, required=True,
                       help='Directory containing videos')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for frames')
    parser.add_argument('--mode', type=str, default='smart',
                       choices=['smart', 'uniform'],
                       help='Extraction mode')
    parser.add_argument('--max_frames', type=int, default=500,
                       help='Max frames per video')
    parser.add_argument('--size', type=int, nargs=2, default=[640, 480],
                       help='Frame size (width height)')
    
    args = parser.parse_args()
    
    extractor = VideoFrameExtractor(
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        sample_rate=args.mode,
        max_frames_per_video=args.max_frames,
        frame_size=tuple(args.size),
    )
    
    extractor.extract_all_videos()


if __name__ == '__main__':
    main()