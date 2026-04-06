"""
PyTorch Dataset for toothbrush detection.
Handles loading images and bounding box annotations.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import cv2
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ToothbrushDataset(Dataset):
    def __init__(
        self,
        image_dir,
        annotation_dir,
        img_size=416,
        is_training=True,
        min_bbox_width=0.01,
        min_bbox_height=0.01,
    ):
        self.image_dir = Path(image_dir)
        self.annotation_dir = Path(annotation_dir)
        self.img_size = img_size
        self.is_training = is_training
        self.min_width = min_bbox_width
        self.min_height = min_bbox_height

        # Collect image files that have annotation files
        self.samples = []
        for ext in ("*.jpg", "*.png"):
            for img_path in self.image_dir.glob(ext):
                ann_path = self.annotation_dir / f"{img_path.stem}.txt"
                if ann_path.exists():
                    self.samples.append((img_path, ann_path))

        if len(self.samples) == 0:
            raise ValueError("No valid image-annotation pairs found")

        # Transforms for positive samples (with bbox)
        if is_training:
            self.transform_positive = A.Compose(
                [
                    A.Resize(img_size, img_size),
                    A.HorizontalFlip(p=0.5),
                    A.RandomBrightnessContrast(p=0.3),
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                    ToTensorV2(),
                ],
                bbox_params=A.BboxParams(
                    format="yolo",
                    label_fields=["class_labels"],
                    min_visibility=0.2,
                    min_area=10.0,
                ),
            )
        else:
            self.transform_positive = A.Compose(
                [
                    A.Resize(img_size, img_size),
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                    ToTensorV2(),
                ],
                bbox_params=A.BboxParams(
                    format="yolo",
                    label_fields=["class_labels"],
                ),
            )

        # Transform for negative samples (no bbox tracking)
        self.transform_negative = A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5) if is_training else A.NoOp(),
                A.RandomBrightnessContrast(p=0.3) if is_training else A.NoOp(),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2(),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            image: Tensor (3, H, W)
            target: Dict with:
                - 'boxes': Tensor (N, 4) - YOLO format [x_center, y_center, w, h]
                - 'labels': Tensor (N,)
                - 'has_object': bool
        """
        img_path, ann_path = self.samples[idx]

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load first valid bbox (if exists)
        bbox = self._load_first_valid_bbox(ann_path)

        if bbox is not None:
            # POSITIVE SAMPLE - has toothbrush
            bbox = self._clamp_bbox(bbox)
            bboxes = [bbox]
            class_labels = [0]

            try:
                transformed = self.transform_positive(
                    image=image,
                    bboxes=bboxes,
                    class_labels=class_labels
                )
                image = transformed['image']
                bboxes = transformed.get('bboxes', [])
                class_labels = transformed.get('class_labels', [])

                if len(bboxes) == 0:
                    # Bbox lost during augmentation
                    has_object = False
                    boxes = torch.zeros((0, 4), dtype=torch.float32)
                    labels = torch.zeros((0,), dtype=torch.int64)
                else:
                    has_object = True
                    boxes = torch.tensor(bboxes, dtype=torch.float32)
                    labels = torch.tensor(class_labels, dtype=torch.int64)

            except Exception as e:
                # Transform failed - treat as negative
                print(f"Warning: Transform failed for {img_path.name}: {e}")
                transformed = self.transform_negative(image=image)
                image = transformed['image']
                has_object = False
                boxes = torch.zeros((0, 4), dtype=torch.float32)
                labels = torch.zeros((0,), dtype=torch.int64)

        else:
            # NEGATIVE SAMPLE - no toothbrush
            transformed = self.transform_negative(image=image)
            image = transformed['image']
            has_object = False
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'has_object': has_object,
            'image_id': idx,
        }

        return image, target

    def _load_first_valid_bbox(self, ann_path):
        """
        Load first valid bounding box from annotation file.
        Returns None if no valid bbox found (negative sample).
        """
        with open(ann_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    try:
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # Check minimum size (filter point annotations)
                        if width < self.min_width or height < self.min_height:
                            continue

                        # Check if in valid range
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1):
                            continue
                        if not (0 < width <= 1 and 0 < height <= 1):
                            continue

                        # Valid bbox found
                        return [x_center, y_center, width, height]

                    except (ValueError, IndexError):
                        continue

        # No valid bbox found
        return None

    def _clamp_bbox(self, bbox):
        """
        Clamp bbox values to valid range [0, 1] to handle floating point errors.
        """
        x_center, y_center, width, height = bbox

        # Small epsilon to avoid exactly 0 or 1
        epsilon = 1e-5

        # Clamp width and height first
        width = max(epsilon, min(1.0 - epsilon, width))
        height = max(epsilon, min(1.0 - epsilon, height))

        # Calculate half sizes
        half_w = width / 2.0
        half_h = height / 2.0

        # Clamp center to ensure bbox stays in bounds
        x_center = max(half_w + epsilon, min(1.0 - half_w - epsilon, x_center))
        y_center = max(half_h + epsilon, min(1.0 - half_h - epsilon, y_center))

        return [x_center, y_center, width, height]


def collate_fn(batch):
    images = []
    targets = []

    for img, target in batch:
        images.append(img)
        targets.append(target)

    images = torch.stack(images, 0)
    return images, targets


def create_dataloaders(
    train_img_dir,
    train_ann_dir,
    val_img_dir,
    val_ann_dir,
    batch_size=16,
    img_size=416,
    num_workers=4,
):
    train_dataset = ToothbrushDataset(
        train_img_dir,
        train_ann_dir,
        img_size=img_size,
        is_training=True,
    )

    val_dataset = ToothbrushDataset(
        val_img_dir,
        val_ann_dir,
        img_size=img_size,
        is_training=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    print(f"Train dataset: {len(train_dataset)} images")
    print(f"Val dataset: {len(val_dataset)} images")

    return train_loader, val_loader
