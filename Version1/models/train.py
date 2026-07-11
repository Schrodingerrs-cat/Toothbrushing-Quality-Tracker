"""
Training script for toothbrush detector.
Includes checkpointing, validation, and tensorboard logging.
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import argparse
from tqdm import tqdm
import json
import numpy as np
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.brush_detector import ToothbrushDetector, DetectionLoss
from preprocessing.dataset import create_dataloaders


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        loss_fn,
        device,
        checkpoint_dir,
        log_dir,
        max_epochs=100,
        patience=10,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.max_epochs = max_epochs
        self.patience = patience

        # Directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir)

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        self.training_history = []

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()

        epoch_losses = {
            'total': [],
            'box': [],
            'conf': [],
        }

        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch+1}/{self.max_epochs}')

        for images, targets in pbar:
            images = images.to(self.device)

            # Forward pass
            predictions = self.model(images)
            loss, loss_dict = self.loss_fn(predictions, targets)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Record losses
            epoch_losses['total'].append(loss_dict['loss'])
            epoch_losses['box'].append(loss_dict['box_loss'])
            epoch_losses['conf'].append(loss_dict['conf_loss'])

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_dict['loss']:.4f}",
                'box': f"{loss_dict['box_loss']:.4f}",
                'conf': f"{loss_dict['conf_loss']:.4f}",
            })

        # Compute epoch averages
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}

        return avg_losses

    def validate(self):
        """Validate on validation set"""
        self.model.eval()

        val_losses = {
            'total': [],
            'box': [],
            'conf': [],
        }

        with torch.no_grad():
            for images, targets in tqdm(self.val_loader, desc='Validation'):
                images = images.to(self.device)

                predictions = self.model(images)
                loss, loss_dict = self.loss_fn(predictions, targets)

                val_losses['total'].append(loss_dict['loss'])
                val_losses['box'].append(loss_dict['box_loss'])
                val_losses['conf'].append(loss_dict['conf_loss'])

        avg_losses = {k: np.mean(v) for k, v in val_losses.items()}

        return avg_losses

    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history,
        }

        # Save latest checkpoint
        latest_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model (val_loss: {self.best_val_loss:.4f})")

    def load_checkpoint(self, checkpoint_path):
        """Load checkpoint to resume training"""
        checkpoint = torch.load(checkpoint_path)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.training_history = checkpoint['training_history']

        print(f"Loaded checkpoint from epoch {self.current_epoch}")

    def train(self):
        """Main training loop"""
        print("\n" + "="*60)
        print("TRAINING TOOTHBRUSH DETECTOR")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Max epochs: {self.max_epochs}")
        print(f"Patience: {self.patience}")
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
        print("="*60 + "\n")

        for epoch in range(self.current_epoch, self.max_epochs):
            self.current_epoch = epoch

            # Train
            train_losses = self.train_epoch()

            # Validate
            val_losses = self.validate()

            # Log to tensorboard
            self.writer.add_scalar('Loss/train', train_losses['total'], epoch)
            self.writer.add_scalar('Loss/val', val_losses['total'], epoch)
            self.writer.add_scalar('BoxLoss/train', train_losses['box'], epoch)
            self.writer.add_scalar('BoxLoss/val', val_losses['box'], epoch)
            self.writer.add_scalar('ConfLoss/train', train_losses['conf'], epoch)
            self.writer.add_scalar('ConfLoss/val', val_losses['conf'], epoch)

            # Record history
            self.training_history.append({
                'epoch': epoch,
                'train_loss': train_losses['total'],
                'val_loss': val_losses['total'],
            })

            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.max_epochs}")
            print(f"  Train Loss: {train_losses['total']:.4f} (box: {train_losses['box']:.4f}, conf: {train_losses['conf']:.4f})")
            print(f"  Val Loss:   {val_losses['total']:.4f} (box: {val_losses['box']:.4f}, conf: {val_losses['conf']:.4f})")

            # Check for improvement
            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                self.epochs_without_improvement = 0
                self.save_checkpoint(is_best=True)
            else:
                self.epochs_without_improvement += 1
                self.save_checkpoint(is_best=False)

            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                print(f"\nEarly stopping triggered (no improvement for {self.patience} epochs)")
                break

        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Checkpoints saved to: {self.checkpoint_dir}")
        print("="*60 + "\n")

        self.writer.close()

        # Save training history
        history_path = self.checkpoint_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Train toothbrush detector')

    # Data
    parser.add_argument('--train_images', type=str, required=True)
    parser.add_argument('--train_annotations', type=str, required=True)
    parser.add_argument('--val_images', type=str, required=True)
    parser.add_argument('--val_annotations', type=str, required=True)

    # Training
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--img_size', type=int, default=416)
    parser.add_argument('--patience', type=int, default=10)

    # Model
    parser.add_argument('--pretrained', action='store_true', default=True)
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume')

    # Output
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints')
    parser.add_argument('--log_dir', type=str, default='runs/training')

    # Device
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    print("\n" + "="*60)
    print("CONFIGURATION")
    print("="*60)
    for arg, value in vars(args).items():
        print(f"{arg:20s}: {value}")
    print("="*60 + "\n")

    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        train_img_dir=args.train_images,
        train_ann_dir=args.train_annotations,
        val_img_dir=args.val_images,
        val_ann_dir=args.val_annotations,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=4
    )

    # Create model
    model = ToothbrushDetector(pretrained=args.pretrained, img_size=args.img_size)

    # Loss function
    loss_fn = DetectionLoss(lambda_box=5.0, lambda_conf=1.0)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        max_epochs=args.epochs,
        patience=args.patience,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()


if __name__ == '__main__':
    main()
