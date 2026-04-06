"""
v3 Augmentation: stronger transforms including MotionBlur, CLAHE, RandomGamma,
CoarseDropout, ColorJitter, RandomResizedCrop. Supports 160/224/416.
"""
import cv2
import numpy as np
from pathlib import Path
import argparse
import random

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALB = True
except ImportError:
    HAS_ALB = False


def _to_grayscale_3ch(img, **kwargs):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def load_yolo(ann_path):
    bboxes, labels = [], []
    with open(ann_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                labels.append(int(parts[0]))
                bboxes.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    return bboxes, labels


def save_yolo(ann_path, bboxes, labels):
    with open(ann_path, "w") as f:
        for bbox, label in zip(bboxes, labels):
            f.write(f"{label} " + " ".join(f"{x:.6f}" for x in bbox) + "\n")


def has_valid_bbox(bboxes, min_wh=0.01):
    for b in bboxes:
        if len(b) >= 4 and b[2] >= min_wh and b[3] >= min_wh:
            return True
    return False


def build_transform(img_size, is_color, is_training=True, with_bbox=True):
    if not HAS_ALB:
        raise ImportError("albumentations required: pip install albumentations")
    resize = A.Resize(img_size, img_size)
    if not is_color:
        gray = A.Lambda(name="to_grayscale_3ch", image=_to_grayscale_3ch)
    else:
        gray = A.NoOp()

    if is_training:
        # API compatibility
        try:
            gauss_noise = A.GaussNoise(std_range=(0.02, 0.08), p=0.1)
        except (TypeError, ValueError):
            gauss_noise = A.GaussNoise(var_limit=(10, 50), p=0.1)
        try:
            img_compression = A.ImageCompression(quality_range=(70, 100), p=0.1)
        except (TypeError, ValueError):
            img_compression = A.ImageCompression(quality_lower=70, quality_upper=100, p=0.1)

        geom_list = [
            # Geometric
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.7, 1.0),
                ratio=(0.85, 1.15),
                p=0.3,
            ),
            # Photometric
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.2),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2),
            # Noise / blur
            A.MotionBlur(blur_limit=(3, 7), p=0.15),
            A.GaussianBlur(blur_limit=(3, 7), p=0.1),
            gauss_noise,
            img_compression,
            # Occlusion simulation
            A.CoarseDropout(
                num_holes_range=(1, 3),
                hole_height_range=(0.03, 0.1),
                hole_width_range=(0.03, 0.1),
                fill=0,
                p=0.2,
            ),
        ]
    else:
        geom_list = []

    bbox_params = A.BboxParams(format="yolo", min_visibility=0.2, min_area=1.0) if (is_training and with_bbox) else None
    return A.Compose([resize, gray] + geom_list, bbox_params=bbox_params)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=str, required=True)
    p.add_argument("--annotations", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--count", type=int, default=5, help="Augmented copies per image")
    p.add_argument("--img_size", type=int, default=224, choices=[160, 224, 416])
    p.add_argument("--color", action="store_true", help="RGB augmentation")
    p.add_argument("--grayscale", action="store_true", help="Convert to grayscale (3ch) then augment")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not args.color and not args.grayscale:
        args.color = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    img_dir = Path(args.images)
    ann_dir = Path(args.annotations)
    out_img = Path(args.output) / "images"
    out_ann = Path(args.output) / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_ann.mkdir(parents=True, exist_ok=True)
    transform_pos = build_transform(args.img_size, is_color=args.color, is_training=True, with_bbox=True)
    transform_neg = build_transform(args.img_size, is_color=args.color, is_training=True, with_bbox=False)
    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
    for img_path in images:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.exists():
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bboxes, labels = load_yolo(ann_path)
        positive = has_valid_bbox(bboxes)
        for i in range(args.count + 1):
            suffix = "_orig" if i == 0 else f"_aug{i:03d}"
            name = img_path.stem + suffix
            try:
                if positive and bboxes:
                    t = transform_pos(image=image, bboxes=bboxes, class_labels=labels)
                    out_im = t["image"]
                    out_boxes = t.get("bboxes", [])
                    out_labels = t.get("class_labels", labels)
                    if not out_boxes:
                        continue
                else:
                    t = transform_neg(image=image)
                    out_im = t["image"]
                    out_boxes = bboxes
                    out_labels = labels
            except Exception:
                continue
            out_im_bgr = cv2.cvtColor(out_im, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_img / f"{name}.jpg"), out_im_bgr)
            save_yolo(out_ann / f"{name}.txt", out_boxes, out_labels)
    print(f"Augmented ({'color' if args.color else 'grayscale'}, {args.img_size}x{args.img_size}) -> {args.output}")


if __name__ == "__main__":
    main()
