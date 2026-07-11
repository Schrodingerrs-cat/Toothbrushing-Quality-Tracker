"""
Export PyTorch model to ONNX format for Raspberry Pi.
ONNX Runtime works on ARM and is much lighter than PyTorch.
"""

import torch
import argparse
from pathlib import Path

from brush_detector import ToothbrushDetector


def export_to_onnx(checkpoint_path, output_path, img_size=416):
    """
    Export model to ONNX format.
    """
    print("="*60)
    print("EXPORTING MODEL TO ONNX")
    print("="*60)
    
    # Load model
    print(f"Loading checkpoint: {checkpoint_path}")
    model = ToothbrushDetector(pretrained=False, img_size=img_size)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.cpu()
    
    print("✓ Model loaded")
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, img_size, img_size)
    
    # Export to ONNX
    print("Exporting to ONNX...")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ Exported to: {output_path}")
    
    # Check file size
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"✓ Model size: {size_mb:.2f} MB")
    
    # Test ONNX model
    print("\nTesting ONNX model...")
    try:
        import onnx
        import onnxruntime as ort
        
        # Load and check model
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print("✓ ONNX model is valid")
        
        # Test inference
        ort_session = ort.InferenceSession(str(output_path))
        
        # Run test
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        ort_outputs = ort_session.run(None, ort_inputs)
        
        print(f"✓ Test inference successful - output shape: {ort_outputs[0].shape}")
        
    except ImportError:
        print("⚠ onnx/onnxruntime not installed - skipping validation")
        print("  Install with: pip install onnx onnxruntime")
    except Exception as e:
        print(f"⚠ Validation failed: {e}")
    
    print("="*60)
    print("ONNX EXPORT COMPLETE")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Export model to ONNX')
    parser.add_argument('--checkpoint', type=str, 
                       default='models/checkpoints/best_model.pth',
                       help='Path to trained checkpoint')
    parser.add_argument('--output', type=str,
                       default='models/brush_detector.onnx',
                       help='Output ONNX file')
    parser.add_argument('--img_size', type=int, default=416,
                       help='Input image size')
    
    args = parser.parse_args()
    
    export_to_onnx(args.checkpoint, args.output, args.img_size)


if __name__ == '__main__':
    main()