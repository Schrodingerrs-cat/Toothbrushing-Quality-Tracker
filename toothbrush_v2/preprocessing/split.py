"""
Train/val/test split preserving augmentation groups (same base name -> same split).
"""
import shutil
import random
from pathlib import Path
from collections import defaultdict
import argparse


def base_name(stem):
    if "_orig" in stem:
        return stem.replace("_orig", "")
    if "_aug" in stem:
        return stem.split("_aug")[0]
    return stem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    assert abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) < 1e-3
    random.seed(args.seed)
    img_dir = Path(args.images)
    ann_dir = Path(args.annotations)
    out = Path(args.output)
    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
    groups = defaultdict(list)
    for img_path in images:
        groups[base_name(img_path.stem)].append(img_path)
    bases = list(groups.keys())
    random.shuffle(bases)
    n = len(bases)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    train_bases = set(bases[:n_train])
    val_bases = set(bases[n_train : n_train + n_val])
    test_bases = set(bases[n_train + n_val :])
    for split_name, base_set in (("train", train_bases), ("val", val_bases), ("test", test_bases)):
        out_img = out / split_name / "images"
        out_ann = out / split_name / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_ann.mkdir(parents=True, exist_ok=True)
        for b in base_set:
            for img_path in groups[b]:
                ann_path = ann_dir / f"{img_path.stem}.txt"
                shutil.copy(img_path, out_img / img_path.name)
                if ann_path.exists():
                    shutil.copy(ann_path, out_ann / ann_path.name)
    print(f"Split -> {out}  train/val/test base groups: {len(train_bases)}/{len(val_bases)}/{len(test_bases)}")


if __name__ == "__main__":
    main()
