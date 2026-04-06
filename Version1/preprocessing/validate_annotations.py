"""
Validate and fix YOLO annotations.
Removes or fixes invalid bounding boxes.
"""

import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import shutil


class AnnotationValidator:
    def __init__(self, min_bbox_size=0.01):
        """
        Args:
            min_bbox_size: Minimum bbox width/height (normalized)
        """
        self.min_size = min_bbox_size
        self.stats = {
            'total_files': 0,
            'total_boxes': 0,
            'fixed_out_of_range': 0,
            'removed_too_small': 0,
            'removed_invalid': 0,
            'files_with_errors': 0,
            'clean_files': 0,
        }
    
    def validate_and_fix_dataset(self, image_dir, annotation_dir, output_dir):
        """
        Validate all annotations and create cleaned versions.
        """
        image_dir = Path(image_dir)
        annotation_dir = Path(annotation_dir)
        output_dir = Path(output_dir)
        
        out_img_dir = output_dir / 'images'
        out_ann_dir = output_dir / 'labels'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_ann_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all images
        image_files = list(image_dir.glob('*.jpg')) + \
                     list(image_dir.glob('*.png')) + \
                     list(image_dir.glob('*.jpeg'))
        
        print(f"\n{'='*70}")
        print("ANNOTATION VALIDATION & CLEANING")
        print(f"{'='*70}")
        print(f"Total images: {len(image_files)}")
        print(f"Minimum bbox size: {self.min_size}")
        print(f"{'='*70}\n")
        
        for img_path in tqdm(image_files, desc="Validating"):
            ann_path = annotation_dir / f"{img_path.stem}.txt"
            
            if not ann_path.exists():
                # No annotation - skip
                continue
            
            self.stats['total_files'] += 1
            
            # Validate and fix annotation
            fixed_boxes, had_errors = self._validate_annotation(ann_path)
            
            if had_errors:
                self.stats['files_with_errors'] += 1
            else:
                self.stats['clean_files'] += 1
            
            # Only keep if we have valid boxes
            if len(fixed_boxes) > 0:
                # Copy image
                dst_img = out_img_dir / img_path.name
                shutil.copy(img_path, dst_img)
                
                # Save fixed annotation
                dst_ann = out_ann_dir / f"{img_path.stem}.txt"
                self._save_annotation(dst_ann, fixed_boxes)
        
        self._print_summary(output_dir)
    
    def _validate_annotation(self, ann_path):
        """
        Validate single annotation file.
        
        Returns:
            fixed_boxes: List of valid boxes
            had_errors: Bool indicating if any fixes were needed
        """
        fixed_boxes = []
        had_errors = False
        
        with open(ann_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                
                if len(parts) < 5:
                    # Invalid format
                    had_errors = True
                    self.stats['removed_invalid'] += 1
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                except ValueError:
                    # Can't parse numbers
                    had_errors = True
                    self.stats['removed_invalid'] += 1
                    continue
                
                self.stats['total_boxes'] += 1
                
                # Fix out-of-range values
                original_vals = (x_center, y_center, width, height)
                
                x_center = np.clip(x_center, 0.0, 1.0)
                y_center = np.clip(y_center, 0.0, 1.0)
                width = np.clip(width, 0.0, 1.0)
                height = np.clip(height, 0.0, 1.0)
                
                if (x_center, y_center, width, height) != original_vals:
                    had_errors = True
                    self.stats['fixed_out_of_range'] += 1
                
                # Check for zero or tiny boxes
                if width < self.min_size or height < self.min_size:
                    had_errors = True
                    self.stats['removed_too_small'] += 1
                    continue
                
                # Ensure box doesn't extend outside image
                # Convert to corners
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2
                
                # Clip to image boundaries
                x1 = max(0.0, min(1.0, x1))
                y1 = max(0.0, min(1.0, y1))
                x2 = max(0.0, min(1.0, x2))
                y2 = max(0.0, min(1.0, y2))
                
                # Convert back to center format
                new_width = x2 - x1
                new_height = y2 - y1
                new_x_center = (x1 + x2) / 2
                new_y_center = (y1 + y2) / 2
                
                # Final size check after clipping
                if new_width < self.min_size or new_height < self.min_size:
                    had_errors = True
                    self.stats['removed_too_small'] += 1
                    continue
                
                # Valid box
                fixed_boxes.append({
                    'class_id': class_id,
                    'x_center': new_x_center,
                    'y_center': new_y_center,
                    'width': new_width,
                    'height': new_height
                })
        
        return fixed_boxes, had_errors
    
    def _save_annotation(self, output_path, boxes):
        """Save fixed annotation"""
        with open(output_path, 'w') as f:
            for box in boxes:
                line = (f"{box['class_id']} "
                       f"{box['x_center']:.6f} "
                       f"{box['y_center']:.6f} "
                       f"{box['width']:.6f} "
                       f"{box['height']:.6f}\n")
                f.write(line)
    
    def _print_summary(self, output_dir):
        """Print validation summary"""
        print(f"\n{'='*70}")
        print("VALIDATION SUMMARY")
        print(f"{'='*70}")
        print(f"Files processed:        {self.stats['total_files']}")
        print(f"Total bounding boxes:   {self.stats['total_boxes']}")
        print(f"\nFixes applied:")
        print(f"  Out-of-range clipped: {self.stats['fixed_out_of_range']}")
        print(f"  Too small (removed):  {self.stats['removed_too_small']}")
        print(f"  Invalid (removed):    {self.stats['removed_invalid']}")
        print(f"\nResults:")
        print(f"  Clean files:          {self.stats['clean_files']}")
        print(f"  Fixed files:          {self.stats['files_with_errors']}")
        print(f"\nOutput: {output_dir}")
        print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description='Validate and fix YOLO annotations')
    parser.add_argument('--images', type=str, required=True)
    parser.add_argument('--annotations', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--min_size', type=float, default=0.01,
                       help='Minimum bbox size (normalized)')
    
    args = parser.parse_args()
    
    validator = AnnotationValidator(min_bbox_size=args.min_size)
    validator.validate_and_fix_dataset(
        args.images,
        args.annotations,
        args.output
    )


if __name__ == '__main__':
    main()