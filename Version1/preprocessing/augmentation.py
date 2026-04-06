"""
Enhanced augmentation pipeline with proper handling of:
- Point annotations (no toothbrush present)
- Invalid/malformed bounding boxes
- Negative samples
"""

import albumentations as A
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import json
import random
import warnings

# Suppress albumentations warnings
warnings.filterwarnings('ignore', category=UserWarning, module='albumentations')


class BrushAugmentor:
    def __init__(self, augmentations_per_image=5, seed=42):
        """
        Create augmentation pipeline optimized for toothbrush detection.
        Handles both positive samples (with brush) and negative samples (without).
        """
        random.seed(seed)
        np.random.seed(seed)

        self.aug_count = augmentations_per_image

        # Augmentation for images WITH toothbrush
        self.transform_with_bbox = A.Compose([
            # Geometric transformations
            A.HorizontalFlip(p=0.5),

            A.ShiftScaleRotate(
                shift_limit=0.15,
                scale_limit=0.3,
                rotate_limit=20,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.7
            ),

            A.Perspective(scale=(0.05, 0.15), p=0.3),

            # Color/brightness (bathroom lighting variations)
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.4,
                    contrast_limit=0.4,
                    p=1.0
                ),
                A.HueSaturationValue(
                    hue_shift_limit=15,
                    sat_shift_limit=30,
                    val_shift_limit=30,
                    p=1.0
                ),
                A.RGBShift(
                    r_shift_limit=20,
                    g_shift_limit=20,
                    b_shift_limit=20,
                    p=1.0
                ),
            ], p=0.8),

            # Lighting conditions
            A.OneOf([
                A.RandomGamma(gamma_limit=(70, 130), p=1.0),
                A.CLAHE(clip_limit=4.0, p=1.0),
                A.RandomToneCurve(scale=0.3, p=1.0),
            ], p=0.5),

            # Blur (motion blur from brushing, camera shake)
            A.OneOf([
                A.MotionBlur(blur_limit=7, p=1.0),
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MedianBlur(blur_limit=5, p=1.0),
            ], p=0.4),

            # Noise
            A.OneOf([
                A.GaussNoise(p=1.0),
                A.ISONoise(p=1.0),
            ], p=0.3),

            # Image quality
            A.ImageCompression(quality_range=(60, 100), p=0.3),

            # Occlusion simulation
            A.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(8, 32),
                hole_width_range=(8, 32),
                p=0.2
            ),

        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_area=50,  # Minimum bbox area to keep
            min_visibility=0.2  # Minimum visibility after transforms
        ))

        # Augmentation for images WITHOUT toothbrush (negative samples)
        self.transform_without_bbox = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.15,
                scale_limit=0.3,
                rotate_limit=20,
                p=0.7
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.4,
                contrast_limit=0.4,
                p=0.8
            ),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MedianBlur(blur_limit=5, p=1.0),
            ], p=0.4),
            A.GaussNoise(p=0.3),
            A.ImageCompression(quality_range=(60, 100), p=0.3),
        ])

    def augment_dataset(self, image_dir, annotation_dir, output_dir):
        """
        Augment entire dataset, handling both positive and negative samples.
        """
        image_dir = Path(image_dir)
        annotation_dir = Path(annotation_dir)
        output_dir = Path(output_dir)

        output_img_dir = output_dir / 'images'
        output_ann_dir = output_dir / 'labels'
        output_img_dir.mkdir(parents=True, exist_ok=True)
        output_ann_dir.mkdir(parents=True, exist_ok=True)

        # Get all images
        image_files = list(image_dir.glob('*.jpg')) + \
                     list(image_dir.glob('*.png')) + \
                     list(image_dir.glob('*.jpeg'))

        print(f"\n{'='*70}")
        print(f"AUGMENTATION PIPELINE")
        print(f"{'='*70}")
        print(f"Source images: {len(image_files)}")
        print(f"Augmentations per image: {self.aug_count}")
        print(f"Expected output: ~{len(image_files) * (self.aug_count + 1)} images")
        print(f"{'='*70}\n")

        stats = {
            'total_processed': 0,
            'with_brush': 0,
            'without_brush': 0,
            'invalid_bbox': 0,
            'augmentations_generated': 0,
            'augmentations_failed': 0,
        }

        for img_path in tqdm(image_files, desc="Augmenting dataset"):
            stats['total_processed'] += 1

            # Load image
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"ERROR: Could not read {img_path}")
                continue

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Load annotation
            ann_path = annotation_dir / f"{img_path.stem}.txt"

            if not ann_path.exists():
                print(f"WARNING: No annotation for {img_path.name}, skipping")
                continue

            bboxes, class_labels = self._load_yolo_annotation(ann_path)

            # Classify: positive (has brush) or negative (no brush)
            is_positive_sample = self._has_valid_bbox(bboxes)

            if is_positive_sample:
                stats['with_brush'] += 1
            else:
                stats['without_brush'] += 1

            # Save original
            orig_img_path = output_img_dir / f"{img_path.stem}_orig.jpg"
            orig_ann_path = output_ann_dir / f"{img_path.stem}_orig.txt"

            cv2.imwrite(str(orig_img_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            self._save_yolo_annotation(orig_ann_path, bboxes, class_labels)
            stats['augmentations_generated'] += 1

            # Generate augmentations
            for i in range(self.aug_count):
                try:
                    if is_positive_sample:
                        # Augment with bbox preservation
                        augmented = self.transform_with_bbox(
                            image=image,
                            bboxes=bboxes,
                            class_labels=class_labels
                        )

                        aug_image = augmented['image']
                        aug_bboxes = augmented['bboxes']
                        aug_labels = augmented['class_labels']

                        # Check if bbox survived
                        if len(aug_bboxes) == 0:
                            stats['augmentations_failed'] += 1
                            continue

                        # Validate bbox values
                        if not self._validate_bboxes(aug_bboxes):
                            stats['augmentations_failed'] += 1
                            continue
                    else:
                        # Negative sample - no bbox tracking needed
                        augmented = self.transform_without_bbox(image=image)
                        aug_image = augmented['image']
                        aug_bboxes = bboxes  # Keep original (likely empty or point)
                        aug_labels = class_labels

                    # Save augmented image
                    output_name = f"{img_path.stem}_aug{i:03d}"
                    output_img_path = output_img_dir / f"{output_name}.jpg"
                    aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(output_img_path), aug_image_bgr)

                    # Save augmented annotation
                    output_ann_path = output_ann_dir / f"{output_name}.txt"
                    self._save_yolo_annotation(output_ann_path, aug_bboxes, aug_labels)

                    stats['augmentations_generated'] += 1

                except Exception as e:
                    # Silently skip failed augmentations
                    stats['augmentations_failed'] += 1
                    continue

        print(f"\n{'='*70}")
        print(f"AUGMENTATION SUMMARY")
        print(f"{'='*70}")
        print(f"Images processed:       {stats['total_processed']}")
        print(f"  With toothbrush:      {stats['with_brush']}")
        print(f"  Without toothbrush:   {stats['without_brush']}")
        print(f"  Invalid annotations:  {stats['invalid_bbox']}")
        print(f"\nAugmentations generated: {stats['augmentations_generated']}")
        print(f"Augmentations failed:    {stats['augmentations_failed']}")
        print(f"Output directory:        {output_dir}")
        print(f"{'='*70}\n")

        # Save summary
        summary_path = output_dir / 'augmentation_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(stats, f, indent=2)

    def _load_yolo_annotation(self, ann_path):
        """Load YOLO format annotation"""
        bboxes = []
        class_labels = []

        with open(ann_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    bbox = [float(x) for x in parts[1:5]]
                    bboxes.append(bbox)
                    class_labels.append(class_id)

        return bboxes, class_labels

    def _has_valid_bbox(self, bboxes):
        """
        Check if image has valid bounding boxes (not points).
        Point annotations (width=0, height=0) indicate no object present.
        """
        for bbox in bboxes:
            if len(bbox) >= 4:
                x_center, y_center, width, height = bbox[:4]

                # Check if it's a real bbox (not a point)
                if width > 0.01 and height > 0.01:
                    # Also check if values are in valid range
                    if all(0 <= v <= 1 for v in [x_center, y_center, width, height]):
                        return True

        return False

    def _validate_bboxes(self, bboxes):
        """Validate that all bboxes are within valid ranges"""
        for bbox in bboxes:
            if len(bbox) >= 4:
                x_center, y_center, width, height = bbox[:4]

                # Check range
                if not all(0 <= v <= 1 for v in [x_center, y_center, width, height]):
                    return False

                # Check that bbox has actual size
                if width < 0.01 or height < 0.01:
                    return False

        return True

    def _save_yolo_annotation(self, output_path, bboxes, class_labels):
        """Save YOLO format annotation"""
        with open(output_path, 'w') as f:
            for bbox, label in zip(bboxes, class_labels):
                line = f"{label} " + " ".join([f"{x:.6f}" for x in bbox])
                f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description='Augment consolidated dataset')
    parser.add_argument('--images', type=str, required=True,
                       help='Directory with images')
    parser.add_argument('--annotations', type=str, required=True,
                       help='Directory with annotations')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--count', type=int, default=5,
                       help='Augmentations per image')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')

    args = parser.parse_args()

    augmentor = BrushAugmentor(
        augmentations_per_image=args.count,
        seed=args.seed
    )

    augmentor.augment_dataset(
        args.images,
        args.annotations,
        args.output
    )


if __name__ == '__main__':
    main()
