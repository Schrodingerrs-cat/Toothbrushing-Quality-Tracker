"""
Split augmented dataset into train/val/test sets.
Stratified split to ensure balanced distribution.
"""

import shutil
from pathlib import Path
import random
import argparse
import json
from collections import defaultdict


def split_dataset(
    image_dir,
    annotation_dir,
    output_dir,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
):
    """
    Split dataset into train/val/test with stratification.
    
    Ensures that augmented versions of the same image
    all go into the same split.
    """
    random.seed(seed)
    
    image_dir = Path(image_dir)
    annotation_dir = Path(annotation_dir)
    output_dir = Path(output_dir)
    
    # Get all image files
    image_files = list(image_dir.glob('*.jpg')) + \
                 list(image_dir.glob('*.png')) + \
                 list(image_dir.glob('*.jpeg'))
    
    print(f"\n{'='*70}")
    print("DATASET SPLITTING")
    print(f"{'='*70}")
    print(f"Total images: {len(image_files)}")
    
    # Group images by base name (before augmentation suffix)
    # This ensures augmented versions stay together
    image_groups = defaultdict(list)
    
    for img_path in image_files:
        # Extract base name (before _orig or _aug)
        stem = img_path.stem
        
        if '_orig' in stem:
            base = stem.replace('_orig', '')
        elif '_aug' in stem:
            # Remove _augXXX suffix
            parts = stem.split('_aug')
            base = parts[0]
        else:
            base = stem
        
        image_groups[base].append(img_path)
    
    print(f"Unique base images: {len(image_groups)}")
    print(f"Average augmentations per image: {len(image_files) / len(image_groups):.1f}")
    
    # Split base names
    base_names = list(image_groups.keys())
    random.shuffle(base_names)
    
    n_train = int(len(base_names) * train_ratio)
    n_val = int(len(base_names) * val_ratio)
    
    train_bases = base_names[:n_train]
    val_bases = base_names[n_train:n_train+n_val]
    test_bases = base_names[n_train+n_val:]
    
    # Collect all files for each split
    splits = {
        'train': [],
        'val': [],
        'test': []
    }
    
    for base in train_bases:
        splits['train'].extend(image_groups[base])
    
    for base in val_bases:
        splits['val'].extend(image_groups[base])
    
    for base in test_bases:
        splits['test'].extend(image_groups[base])
    
    print(f"\nSplit distribution:")
    print(f"  Train: {len(splits['train'])} images ({len(train_bases)} base)")
    print(f"  Val:   {len(splits['val'])} images ({len(val_bases)} base)")
    print(f"  Test:  {len(splits['test'])} images ({len(test_bases)} base)")
    
    # Create output directories and copy files
    for split_name, file_list in splits.items():
        out_img_dir = output_dir / split_name / 'images'
        out_ann_dir = output_dir / split_name / 'labels'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_ann_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nCopying {split_name} split...")
        
        for img_path in file_list:
            # Copy image
            dst_img = out_img_dir / img_path.name
            shutil.copy(img_path, dst_img)
            
            # Copy annotation
            ann_path = annotation_dir / f"{img_path.stem}.txt"
            if ann_path.exists():
                dst_ann = out_ann_dir / f"{img_path.stem}.txt"
                shutil.copy(ann_path, dst_ann)
            else:
                print(f"WARNING: No annotation for {img_path.name}")
    
    # Save split info
    split_info = {
        'train': {
            'base_images': len(train_bases),
            'total_images': len(splits['train'])
        },
        'val': {
            'base_images': len(val_bases),
            'total_images': len(splits['val'])
        },
        'test': {
            'base_images': len(test_bases),
            'total_images': len(splits['test'])
        },
        'seed': seed,
        'ratios': {
            'train': train_ratio,
            'val': val_ratio,
            'test': test_ratio
        }
    }
    
    info_path = output_dir / 'split_info.json'
    with open(info_path, 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\n{'='*70}")
    print("SPLIT COMPLETE")
    print(f"Output directory: {output_dir}")
    print(f"Split info saved: {info_path}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description='Split dataset into train/val/test')
    parser.add_argument('--images', type=str, required=True,
                       help='Directory with augmented images')
    parser.add_argument('--annotations', type=str, required=True,
                       help='Directory with annotations')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--test_ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Validate ratios
    total = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total - 1.0) > 0.01:
        raise ValueError(f"Ratios must sum to 1.0, got {total}")
    
    split_dataset(
        args.images,
        args.annotations,
        args.output,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed
    )


if __name__ == '__main__':
    main()