"""
Consolidate datasets from multiple sources, handle duplicates,
and create unified train/val/test splits.
"""

import shutil
from pathlib import Path
import hashlib
from collections import defaultdict
from tqdm import tqdm
import argparse
import json


class DatasetManager:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Track seen images by content hash
        self.image_hashes = {}
        self.duplicate_count = 0
        self.total_count = 0

    def compute_file_hash(self, filepath):
        """Compute MD5 hash of file content"""
        hasher = hashlib.md5()
        with open(filepath, 'rb') as f:
            hasher.update(f.read())
        return hasher.hexdigest()

    def add_dataset(self, image_dir, annotation_dir, dataset_name):
        """
        Add images and annotations from a dataset folder.
        Automatically handles duplicates by content hash.

        Args:
            image_dir: Directory containing images
            annotation_dir: Directory containing YOLO annotations
            dataset_name: Name prefix for this dataset (e.g., 'negative', 'toothbrush')
        """
        image_dir = Path(image_dir)
        annotation_dir = Path(annotation_dir)

        if not image_dir.exists():
            print(f"WARNING: {image_dir} does not exist, skipping")
            return 0

        if not annotation_dir.exists():
            print(f"WARNING: {annotation_dir} does not exist, skipping")
            return 0

        # Create output directories
        out_img_dir = self.output_dir / 'images'
        out_ann_dir = self.output_dir / 'labels'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_ann_dir.mkdir(parents=True, exist_ok=True)

        added = 0

        # Process all images
        image_files = list(image_dir.glob('*.jpg')) + \
                     list(image_dir.glob('*.png')) + \
                     list(image_dir.glob('*.jpeg'))

        print(f"\nProcessing {dataset_name}: {len(image_files)} images")

        for img_path in tqdm(image_files, desc=f"Adding {dataset_name}"):
            self.total_count += 1

            # Check for corresponding annotation
            ann_path = annotation_dir / f"{img_path.stem}.txt"

            if not ann_path.exists():
                print(f"  WARNING: No annotation for {img_path.name}, skipping")
                continue

            # Compute hash to detect duplicates
            img_hash = self.compute_file_hash(img_path)

            if img_hash in self.image_hashes:
                # Duplicate found
                self.duplicate_count += 1
                original = self.image_hashes[img_hash]
                # print(f"  Duplicate: {img_path.name} (same as {original})")
                continue

            # Not a duplicate - add to dataset
            # Create unique filename: dataset_name + original_stem + unique_id
            unique_id = f"{added:05d}"
            new_stem = f"{dataset_name}_{img_path.stem}_{unique_id}"

            # Copy image
            new_img_path = out_img_dir / f"{new_stem}.jpg"
            shutil.copy(img_path, new_img_path)

            # Copy annotation
            new_ann_path = out_ann_dir / f"{new_stem}.txt"
            shutil.copy(ann_path, new_ann_path)

            # Record hash
            self.image_hashes[img_hash] = new_stem
            added += 1

        print(f"  Added: {added} unique images")
        print(f"  Skipped: {len(image_files) - added} duplicates/missing annotations")

        return added

    def get_statistics(self):
        """Get dataset statistics"""
        stats = {
            'total_processed': self.total_count,
            'unique_images': len(self.image_hashes),
            'duplicates_removed': self.duplicate_count,
        }
        return stats


def consolidate_datasets(output_dir):
    """
    Consolidate all your dataset folders into one unified dataset.
    """
    manager = DatasetManager(output_dir)

    print("="*70)
    print("DATASET CONSOLIDATION")
    print("="*70)

    # Dataset sources
    datasets = [
        {
            'images': 'data/extracted_frames',
            'annotations': 'data/annotations',
            'name': 'extracted'
        },
        {
            'images': 'data/Original_dataset/Negative',
            'annotations': 'data/Negative/annotations',
            'name': 'negative'
        },
        {
            'images': 'data/Original_dataset/toothbrush',
            'annotations': 'data/toothbrush/annotations',
            'name': 'toothbrush'
        },
        {
            'images': 'data/Original_dataset/toothbrushing',
            'annotations': 'data/toothbrushing/annotations',
            'name': 'toothbrushing'
        },
    ]

    total_added = 0

    for dataset in datasets:
        added = manager.add_dataset(
            dataset['images'],
            dataset['annotations'],
            dataset['name']
        )
        total_added += added

    # Print summary
    stats = manager.get_statistics()

    print("\n" + "="*70)
    print("CONSOLIDATION SUMMARY")
    print("="*70)
    print(f"Total files processed:    {stats['total_processed']}")
    print(f"Unique images added:      {stats['unique_images']}")
    print(f"Duplicates removed:       {stats['duplicates_removed']}")
    print(f"Output directory:         {output_dir}")
    print("="*70)

    # Save statistics
    stats_path = Path(output_dir) / 'consolidation_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    return stats['unique_images']


def main():
    parser = argparse.ArgumentParser(description='Consolidate multiple dataset folders')
    parser.add_argument('--output', type=str, default='data/consolidated',
                       help='Output directory for consolidated dataset')

    args = parser.parse_args()

    total = consolidate_datasets(args.output)

    print(f"\n✓ Consolidation complete: {total} images ready for training")


if __name__ == '__main__':
    main()
