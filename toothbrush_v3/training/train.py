"""
v3 training script.
Changes from v2:
  - Focal loss + CIoU by default (configurable)
  - Label smoothing (--label_smoothing)
  - Staged fine-tuning: backbone frozen for first N epochs, then unfrozen with lower LR
  - Supports 160x160 input for MobileNet
  - lambda_conf raised to 3.0 by default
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
    p.add_argument("--img_size", type=int, default=224, choices=[160, 224, 416])
    p.add_argument("--grayscale", action="store_true")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3, help="Head learning rate")
    p.add_argument("--backbone_lr", type=float, default=1e-4, help="Backbone LR after unfreeze")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)
    # v3 loss options
    p.add_argument("--lambda_box", type=float, default=5.0)
    p.add_argument("--lambda_conf", type=float, default=3.0, help="Confidence loss weight (v2 was 1.0)")
    p.add_argument("--use_focal", action="store_true", default=True, help="Use focal loss for confidence")
    p.add_argument("--no_focal", action="store_true", help="Disable focal loss, use BCE")
    p.add_argument("--focal_alpha", type=float, default=0.25)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--use_ciou", action="store_true", default=True, help="Use CIoU loss for bbox")
    p.add_argument("--no_ciou", action="store_true", help="Disable CIoU, use L1")
    p.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing (0=off, 0.1=default)")
    # Staged fine-tuning
    p.add_argument("--freeze_epochs", type=int, default=5, help="Epochs to freeze backbone (0=no freeze)")
    args = p.parse_args()

    # Resolve backbone / img_size constraints
    if args.backbone == "resnet":
        args.img_size = 416
    elif args.img_size == 416:
        args.backbone = "resnet"

    if args.no_focal:
        args.use_focal = False
    if args.no_ciou:
        args.use_ciou = False

    device = torch.device(args.device)

    train_loader, val_loader = create_dataloaders(
        args.train_images, args.train_annotations,
        args.val_images, args.val_annotations,
        batch_size=args.batch_size, img_size=args.img_size, grayscale=args.grayscale, num_workers=args.num_workers,
    )

    model = ToothbrushDetector(backbone=args.backbone, pretrained=True, img_size=args.img_size)
    model.to(device)

    loss_fn = DetectionLoss(
        lambda_box=args.lambda_box,
        lambda_conf=args.lambda_conf,
        use_focal=args.use_focal,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        use_ciou=args.use_ciou,
        label_smoothing=args.label_smoothing,
    )

    # --- Staged fine-tuning setup ---
    backbone_frozen = args.freeze_epochs > 0
    if backbone_frozen:
        model.freeze_backbone()
        print(f"Backbone frozen for first {args.freeze_epochs} epochs")
        # Only head params during frozen phase
        optimizer = optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        # Differential LR from start
        param_groups = model.get_param_groups(head_lr=args.lr, backbone_lr=args.backbone_lr)
        optimizer = optim.AdamW(param_groups, weight_decay=1e-4)

    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    no_improve = 0
    history = []

    print(f"Training v3: backbone={args.backbone} img_size={args.img_size} "
          f"focal={args.use_focal} ciou={args.use_ciou} "
          f"label_smooth={args.label_smoothing} lambda_conf={args.lambda_conf}")

    for epoch in range(args.epochs):
        # --- Unfreeze backbone after freeze_epochs ---
        if backbone_frozen and epoch == args.freeze_epochs:
            model.unfreeze_backbone()
            backbone_frozen = False
            # Recreate optimizer with differential LR
            param_groups = model.get_param_groups(head_lr=args.lr, backbone_lr=args.backbone_lr)
            optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
            print(f"Epoch {epoch+1}: backbone unfrozen (head_lr={args.lr}, backbone_lr={args.backbone_lr})")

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
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_val_loss": best_val,
                "backbone": args.backbone,
                "img_size": args.img_size,
            }, ckpt_dir / "best_model.pth")
            print("  -> best")
        else:
            no_improve += 1

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": best_val,
            "backbone": args.backbone,
            "img_size": args.img_size,
        }, ckpt_dir / "latest.pth")

        if no_improve >= args.patience:
            print(f"Early stop at epoch {epoch+1}")
            break

    with open(ckpt_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Done. Best val loss: {best_val:.4f}  Checkpoints: {ckpt_dir}")


if __name__ == "__main__":
    train()
