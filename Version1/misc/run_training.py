"""
Convenience script to run full training pipeline.
Handles data split, augmentation, and training.
"""

import argparse
from pathlib import Path
import shutil
import random
from sklearn.model_selection import train_test_split


def split_dataset(image_dir, annotation_dir, output_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Split dataset into train/val/test sets.
    """
    image_dir = Path(image_dir)
    annotation_dir = Path(annotation_dir)
    output_dir = Path(output_dir)
    
    # Get all image-annotation pairs
    image_files = []
    for img_path in image_dir.glob('*.jpg'):
        ann_path = annotation_dir / f"{img_path.stem}.txt"
        if ann_path.exists():
            image_files.append(img_path.stem)
    
    print(f"Found {len(image_files)} annotated images")
    
    # Shuffle
    random.shuffle(image_files)
    
    # Split
    train_size = int(len(image_files) * train_ratio)
    val_size = int(len(image_files) * val_ratio)
    
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size+val_size]
    test_files = image_files[train_size+val_size:]
    
    print(f"Train: {len(train_files)}")
    print(f"Val:   {len(val_files)}")
    print(f"Test:  {len(test_files)}")
    
    # Create directories
    for split in ['train', 'val', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy files
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, file_list in splits.items():
        for filename in file_list:
            # Copy image
            src_img = image_dir / f"{filename}.jpg"
            dst_img = output_dir / split_name / 'images' / f"{filename}.jpg"
            shutil.copy(src_img, dst_img)
            
            # Copy annotation
            src_ann = annotation_dir / f"{filename}.txt"
            dst_ann = output_dir / split_name / 'labels' / f"{filename}.txt"
            shutil.copy(src_ann, dst_ann)
    
    print(f"\nDataset split saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Full training pipeline')
    parser.add_argument('--images', type=str, required=True, help='Annotated images directory')
    parser.add_argument('--annotations', type=str, required=True, help='Annotations directory')
    parser.add_argument('--output', type=str, default='data/dataset', help='Output directory')
    
    args = parser.parse_args()
    
    # Split dataset
    print("\n" + "="*60)
    print("STEP 1: SPLITTING DATASET")
    print("="*60)
    split_dataset(args.images, args.annotations, args.output)
    
    # Now train
    print("\n" + "="*60)
    print("STEP 2: TRAINING MODEL")
    print("="*60)
    print("Run:")
    print(f"python models/train.py \\")
    print(f"    --train_images {args.output}/train/images \\")
    print(f"    --train_annotations {args.output}/train/labels \\")
    print(f"    --val_images {args.output}/val/images \\")
    print(f"    --val_annotations {args.output}/val/labels \\")
    print(f"    --epochs 100 \\")
    print(f"    --batch_size 16")
    print("="*60)


if __name__ == '__main__':
    main()