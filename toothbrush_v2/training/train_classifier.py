"""
Training script for binary toothbrush presence classification.

Expect directory structure:
  train_root/
    positive/*.jpg
    negative/*.jpg
  val_root/
    positive/*.jpg
    negative/*.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from training.classifier_dataset import create_presence_dataloaders
from training.classifier_model import ToothbrushPresenceClassifier


def train():
    p = argparse.ArgumentParser(description="Train binary toothbrush presence classifier")
    p.add_argument("--train_root", type=str, required=True, help="Train root with positive/ and negative/ subfolders")
    p.add_argument("--val_root", type=str, required=True, help="Val root with positive/ and negative/ subfolders")
    p.add_argument("--backbone", type=str, default="mobilenet", choices=["resnet", "mobilenet"])
    p.add_argument("--img_size", type=int, default=224, choices=[224, 416])
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints_classifier")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)
    args = p.parse_args()

    if args.backbone == "resnet":
        args.img_size = 416
    else:
        args.img_size = 224

    device = torch.device(args.device)

    train_loader, val_loader = create_presence_dataloaders(
        args.train_root,
        args.val_root,
        batch_size=args.batch_size,
        img_size=args.img_size,
        grayscale=args.grayscale,
        num_workers=args.num_workers,
    )

    model = ToothbrushPresenceClassifier(
        backbone=args.backbone,
        pretrained=True,
        img_size=args.img_size,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    no_improve = 0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1} [train]"):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        avg_train_loss = train_loss / train_total
        train_acc = train_correct / train_total if train_total > 0 else 0.0

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch + 1} [val]"):
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                val_loss += loss.item() * labels.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / val_total
        val_acc = val_correct / val_total if val_total > 0 else 0.0

        scheduler.step(val_acc)

        print(
            f"Epoch {epoch + 1} | "
            f"train_loss={avg_train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={avg_val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": best_val_acc,
                    "backbone": args.backbone,
                    "img_size": args.img_size,
                },
                ckpt_dir / "best_classifier.pth",
            )
            print("  -> new best classifier checkpoint")
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_acc": best_val_acc,
                "backbone": args.backbone,
                "img_size": args.img_size,
            },
            ckpt_dir / "latest_classifier.pth",
        )

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    print(f"Done. Best val accuracy: {best_val_acc:.3f}  Checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    train()

