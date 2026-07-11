"""
Prepare model for Raspberry Pi deployment.
Just copies the checkpoint - no TorchScript conversion.
"""

import shutil
from pathlib import Path
import argparse


def prepare_model(checkpoint_path, output_path):
    """
    Simply copy the checkpoint for Pi deployment.
    """
    print("="*60)
    print("PREPARING MODEL FOR RASPBERRY PI")
    print("="*60)

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)

    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy checkpoint
    print(f"Copying: {checkpoint_path} -> {output_path}")
    shutil.copy(checkpoint_path, output_path)

    # Check size
    size_mb = output_path.stat().st_size / (1024 * 1024)

    print(f"✓ Model prepared: {output_path}")
    print(f"✓ Size: {size_mb:.2f} MB")
    print("="*60)
    print("Model ready for Raspberry Pi deployment")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Prepare model for Raspberry Pi')
    parser.add_argument('--checkpoint', type=str,
                       default='models/checkpoints/best_model.pth',
                       help='Path to trained checkpoint')
    parser.add_argument('--output', type=str,
                       default='models/pi_model.pth',
                       help='Output path')

    args = parser.parse_args()

    prepare_model(args.checkpoint, args.output)


if __name__ == '__main__':
    main()
