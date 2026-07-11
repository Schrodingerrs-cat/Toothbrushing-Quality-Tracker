"""
Convert ONNX model to TensorFlow Lite for Raspberry Pi.
TFLite is optimized for ARM devices.
"""

import argparse
from pathlib import Path
import numpy as np


def onnx_to_tflite(onnx_path, output_path):
    """
    Convert ONNX to TFLite.
    Requires: onnx, onnx-tf, tensorflow
    """
    print("="*60)
    print("CONVERTING ONNX TO TENSORFLOW LITE")
    print("="*60)
    
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
        
        # Load ONNX model
        print(f"Loading ONNX model: {onnx_path}")
        onnx_model = onnx.load(onnx_path)
        
        # Convert to TensorFlow
        print("Converting to TensorFlow...")
        tf_rep = prepare(onnx_model)
        
        # Export TensorFlow SavedModel
        temp_saved_model = 'temp_saved_model'
        print(f"Exporting SavedModel to {temp_saved_model}...")
        tf_rep.export_graph(temp_saved_model)
        
        # Convert to TFLite
        print("Converting to TensorFlow Lite...")
        converter = tf.lite.TFLiteConverter.from_saved_model(temp_saved_model)
        
        # Optimizations for Pi
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        
        tflite_model = converter.convert()
        
        # Save TFLite model
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"✓ TFLite model saved: {output_path}")
        print(f"✓ Size: {size_mb:.2f} MB")
        
        # Test TFLite model
        print("\nTesting TFLite model...")
        interpreter = tf.lite.Interpreter(model_path=str(output_path))
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"✓ Input shape: {input_details[0]['shape']}")
        print(f"✓ Output shape: {output_details[0]['shape']}")
        
        # Test inference
        test_input = np.random.randn(*input_details[0]['shape']).astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"✓ Test inference successful - output: {output.shape}")
        
        print("="*60)
        print("TFLITE CONVERSION COMPLETE")
        print("="*60)
        
    except ImportError as e:
        print(f"ERROR: Missing dependencies - {e}")
        print("\nInstall with:")
        print("  pip install onnx onnx-tf tensorflow")
        return False
    except Exception as e:
        print(f"ERROR: Conversion failed - {e}")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Convert ONNX to TFLite')
    parser.add_argument('--onnx', type=str,
                       default='models/brush_detector.onnx',
                       help='Input ONNX file')
    parser.add_argument('--output', type=str,
                       default='models/brush_detector.tflite',
                       help='Output TFLite file')
    
    args = parser.parse_args()
    
    success = onnx_to_tflite(args.onnx, args.output)
    
    if not success:
        print("\n⚠ TFLite conversion failed")
        print("You can still use ONNX model on Pi")


if __name__ == '__main__':
    main()