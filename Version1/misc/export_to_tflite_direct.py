"""
Direct PyTorch to TFLite conversion (bypasses ONNX-TF issues).
"""

import torch
import argparse
from pathlib import Path
import numpy as np

from brush_detector import ToothbrushDetector


def pytorch_to_tflite_direct(checkpoint_path, output_path, img_size=416):
    """
    Convert PyTorch model directly to TFLite using ai_edge_torch.
    """
    print("="*60)
    print("DIRECT PYTORCH TO TFLITE CONVERSION")
    print("="*60)
    
    try:
        import ai_edge_torch
    except ImportError:
        print("ERROR: ai_edge_torch not installed")
        print("Install with: pip install ai-edge-torch")
        return False
    
    # Load PyTorch model
    print(f"Loading checkpoint: {checkpoint_path}")
    model = ToothbrushDetector(pretrained=False, img_size=img_size)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✓ Model loaded")
    
    # Create sample input
    sample_input = (torch.randn(1, 3, img_size, img_size),)
    
    # Convert to TFLite
    print("Converting to TFLite...")
    try:
        edge_model = ai_edge_torch.convert(model, sample_input)
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        edge_model.export(str(output_path))
        
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✓ TFLite model saved: {output_path}")
        print(f"✓ Size: {size_mb:.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"ERROR: Conversion failed - {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                       default='models/checkpoints/best_model.pth')
    parser.add_argument('--output', type=str,
                       default='models/brush_detector.tflite')
    
    args = parser.parse_args()
    
    success = pytorch_to_tflite_direct(args.checkpoint, args.output)
    
    if not success:
        print("\nFailed to create TFLite model")
        print("You can still use ONNX on Pi")


if __name__ == '__main__':
    main()