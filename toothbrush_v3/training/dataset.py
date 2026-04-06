"""
v3 Dataset for toothbrush detection. Supports RGB and grayscale (3-channel gray).
Stronger augmentations: MotionBlur, CLAHE, RandomGamma, CoarseDropout, ColorJitter, RandomResizedCrop.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
from pathlib import Path

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALB = True
except ImportError:
    HAS_ALB = False

MIN_BBOX = 0.01


def _to_grayscale_3ch(img, **kwargs):
    """Convert to 3-channel grayscale (multiprocessing-safe, no lambda)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def _build_v3_augmentations(img_size, grayscale, is_training):
    """Build the v3 augmentation pipeline with stronger transforms."""
    if not HAS_ALB:
        raise ImportError("albumentations required")

    norm = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if grayscale:
        gray = A.Lambda(name="gray3ch", image=_to_grayscale_3ch)
    else:
        gray = A.NoOp()

    if is_training:
        # Albumentations API compatibility
        try:
            gauss_noise = A.GaussNoise(std_range=(0.02, 0.08), p=0.1)
        except (TypeError, ValueError):
            gauss_noise = A.GaussNoise(var_limit=(10, 50), p=0.1)
        try:
            img_compression = A.ImageCompression(quality_range=(70, 100), p=0.1)
        except (TypeError, ValueError):
            img_compression = A.ImageCompression(quality_lower=70, quality_upper=100, p=0.1)

        train_extra = [
            # Geometric
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.7, 1.0),
                ratio=(0.85, 1.15),
                p=0.3,
            ),
            # Photometric — aggressive brightness range to handle dim/dark environments
            A.RandomBrightnessContrast(brightness_limit=(-0.4, 0.2), contrast_limit=0.3, p=0.5),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15, hue=0.05, p=0.3),
            A.RandomGamma(gamma_limit=(40, 150), p=0.3),
            A.CLAHE(clip_limit=(1.0, 6.0), tile_grid_size=(8, 8), p=0.3),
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
        train_extra = []

    return gray, train_extra, norm


class ToothbrushDataset(Dataset):
    def __init__(self, image_dir, annotation_dir, img_size=224, grayscale=False, is_training=True):
        self.image_dir = Path(image_dir)
        self.annotation_dir = Path(annotation_dir)
        self.img_size = img_size
        self.grayscale = grayscale
        self.is_training = is_training
        self.samples = []
        for ext in ("*.jpg", "*.png", "*.jpeg"):
            for img_path in self.image_dir.glob(ext):
                ann_path = self.annotation_dir / f"{img_path.stem}.txt"
                if ann_path.exists():
                    self.samples.append((img_path, ann_path))
        if not self.samples:
            raise ValueError(f"No image-annotation pairs in {image_dir}")
        self._build_transforms()

    def _build_transforms(self):
        gray, train_extra, norm = _build_v3_augmentations(self.img_size, self.grayscale, self.is_training)

        self.transform_pos = A.Compose(
            [A.Resize(self.img_size, self.img_size), gray] + train_extra + [norm, ToTensorV2()],
            bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.2, min_area=10.0),
        )
        self.transform_neg = A.Compose(
            [A.Resize(self.img_size, self.img_size), gray] + train_extra + [norm, ToTensorV2()],
        )

    def __len__(self):
        return len(self.samples)

    def _load_bbox(self, ann_path):
        with open(ann_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    w, h = float(parts[3]), float(parts[4])
                    if w >= MIN_BBOX and h >= MIN_BBOX:
                        return [float(parts[1]), float(parts[2]), w, h], [0]
        return None, []

    def __getitem__(self, idx):
        img_path, ann_path = self.samples[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Cannot load {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bbox, labels = self._load_bbox(ann_path)
        if bbox is not None:
            try:
                t = self.transform_pos(image=image, bboxes=[bbox], class_labels=labels)
                img = t["image"]
                bboxes = t.get("bboxes", [])
                if not bboxes:
                    has_object = False
                    boxes = torch.zeros(0, 4)
                else:
                    has_object = True
                    boxes = torch.tensor(bboxes, dtype=torch.float32)
            except Exception:
                t = self.transform_neg(image=image)
                img = t["image"]
                has_object = False
                boxes = torch.zeros(0, 4)
        else:
            t = self.transform_neg(image=image)
            img = t["image"]
            has_object = False
            boxes = torch.zeros(0, 4)
        return img, {"boxes": boxes, "has_object": has_object, "labels": torch.zeros(0, dtype=torch.long) if not has_object else torch.tensor([0])}


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    return images, targets


def create_dataloaders(train_img_dir, train_ann_dir, val_img_dir, val_ann_dir, batch_size=16, img_size=224, grayscale=False, num_workers=0):
    train_ds = ToothbrushDataset(train_img_dir, train_ann_dir, img_size=img_size, grayscale=grayscale, is_training=True)
    val_ds = ToothbrushDataset(val_img_dir, val_ann_dir, img_size=img_size, grayscale=grayscale, is_training=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    return train_loader, val_loader
