"""
Training script. --backbone resnet|mobilenet, --img_size 416|224.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import json
import argparse

from training.dataset import create_dataloaders
from training.model import ToothbrushDetector
from training.loss import DetectionLoss


def train():
    p = argparse.ArgumentParser()
    p.add_argument("--train_images", type=str, required=True)
    p.add_argument("--train_annotations", type=str, required=True)
    p.add_argument("--val_images", type=str, required=True)
    p.add_argument("--val_annotations", type=str, required=True)
    p.add_argument("--backbone", type=str, default="mobilenet", choices=["resnet", "mobilenet"])
    p.add_argument("--img_size", type=int, default=224, choices=[224, 416])
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)
    args = p.parse_args()
    if args.backbone == "resnet":
        args.img_size = 416
    else:
        args.img_size = 224
    device = torch.device(args.device)
    train_loader, val_loader = create_dataloaders(
        args.train_images, args.train_annotations,
        args.val_images, args.val_annotations,
        batch_size=args.batch_size, img_size=args.img_size, grayscale=args.grayscale, num_workers=args.num_workers,
    )
    model = ToothbrushDetector(backbone=args.backbone, pretrained=True, img_size=args.img_size)
    loss_fn = DetectionLoss(lambda_box=5.0, lambda_conf=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    no_improve = 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images = images.to(device)
            pred = model(images)
            loss, _ = loss_fn(pred, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        model.eval()
        val_losses = []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                pred = model(images)
                loss, _ = loss_fn(pred, targets)
                val_losses.append(loss.item())
        avg_train = sum(train_losses) / len(train_losses)
        avg_val = sum(val_losses) / len(val_losses)
        scheduler.step(avg_val)
        history.append({"epoch": epoch, "train_loss": avg_train, "val_loss": avg_val})
        print(f"Epoch {epoch+1}  train={avg_train:.4f}  val={avg_val:.4f}")
        if avg_val < best_val:
            best_val = avg_val
            no_improve = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "best_val_loss": best_val}, ckpt_dir / "best_model.pth")
            print("  -> best")
        else:
            no_improve += 1
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "best_val_loss": best_val}, ckpt_dir / "latest.pth")
        if no_improve >= args.patience:
            print(f"Early stop at epoch {epoch+1}")
            break
    with open(ckpt_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Best val loss: {best_val:.4f}  Checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    train()
