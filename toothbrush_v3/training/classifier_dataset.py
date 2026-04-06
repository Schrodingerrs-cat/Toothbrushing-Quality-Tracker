"""
v3 Binary toothbrush presence dataset with stronger augmentations.

Directory structure:
  root/
    positive/*.jpg
    negative/*.jpg
"""
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    HAS_ALB = True
except ImportError:
    HAS_ALB = False


def _to_grayscale_3ch(img, **kwargs):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


class ToothbrushPresenceDataset(Dataset):
    def __init__(self, root_dir, img_size=224, grayscale=False, is_training=True):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.grayscale = grayscale
        self.is_training = is_training
        self.samples = []

        pos_dir = self.root_dir / "positive"
        neg_dir = self.root_dir / "negative"

        for label_dir, label in ((pos_dir, 1), (neg_dir, 0)):
            if not label_dir.exists():
                continue
            for ext in ("*.jpg", "*.png", "*.jpeg"):
                for img_path in label_dir.glob(ext):
                    self.samples.append((img_path, label))

        if not self.samples:
            raise ValueError(f"No images found under {self.root_dir} with positive/ and negative/ subfolders")

        self._build_transforms()

    def _build_transforms(self):
        if not HAS_ALB:
            raise ImportError("albumentations required for ToothbrushPresenceDataset")

        if self.grayscale:
            gray = A.Lambda(name="gray3ch", image=_to_grayscale_3ch)
        else:
            gray = A.NoOp()

        # API compatibility
        try:
            gauss_noise = A.GaussNoise(std_range=(0.02, 0.08), p=0.1)
        except (TypeError, ValueError):
            gauss_noise = A.GaussNoise(var_limit=(10, 50), p=0.1)
        try:
            img_compression = A.ImageCompression(quality_range=(70, 100), p=0.1)
        except TypeError:
            img_compression = A.ImageCompression(quality_lower=70, quality_upper=100, p=0.1)

        geom_list = (
            [
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.3),
                A.RandomResizedCrop(
                    size=(self.img_size, self.img_size),
                    scale=(0.7, 1.0),
                    ratio=(0.85, 1.15),
                    p=0.3,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.3),
                A.RandomGamma(gamma_limit=(80, 120), p=0.2),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2),
                A.MotionBlur(blur_limit=(3, 7), p=0.15),
                A.GaussianBlur(blur_limit=(3, 7), p=0.1),
                gauss_noise,
                img_compression,
                A.CoarseDropout(
                    num_holes_range=(1, 3),
                    hole_height_range=(0.03, 0.1),
                    hole_width_range=(0.03, 0.1),
                    fill=0,
                    p=0.2,
                ),
            ]
            if self.is_training
            else []
        )

        norm = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        self.transform = A.Compose(
            [A.Resize(self.img_size, self.img_size), gray] + geom_list + [norm, ToTensorV2()]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Cannot load {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        t = self.transform(image=image)
        img = t["image"]
        y = torch.tensor(label, dtype=torch.float32)
        return img, y


def create_presence_dataloaders(
    train_root,
    val_root,
    batch_size=32,
    img_size=224,
    grayscale=False,
    num_workers=0,
):
    train_ds = ToothbrushPresenceDataset(train_root, img_size=img_size, grayscale=grayscale, is_training=True)
    val_ds = ToothbrushPresenceDataset(val_root, img_size=img_size, grayscale=grayscale, is_training=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
