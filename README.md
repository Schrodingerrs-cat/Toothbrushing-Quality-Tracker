# ML Toothbrush Tracker for Raspberry Pi

Your trained CNN running on Pi!

## Quick Start
```bash
cd ~/pi_ml_deployment

# Install tflite-runtime (RECOMMENDED - fast and lightweight)
pip install tflite-runtime

# Run
python run_pi_ml.py
```

## Alternative: Install ONNX Runtime
```bash
pip3 install onnxruntime --break-system-packages
python run_pi_ml.py
```

## Controls

- **SPACE**: Start/Stop brushing session
- **q**: Quit
- **r**: Reset tracker

## Performance

**With TFLite:**
- CNN: ~8-12 FPS
- Template: ~15 FPS
- Overall: Smooth!

**With ONNX:**
- CNN: ~3-5 FPS
- Template: ~15 FPS
- Overall: Usable

## Files

- `models/brush_detector.tflite` - TFLite model (83MB, FAST)
- `models/brush_detector.onnx` - ONNX model (44MB, backup)
- `run_pi_ml.py` - Main script (auto-detects runtime)
- `core/brushing_session.py` - Session management
- `tracking/tflite_tracker.py` - TFLite tracker
- `tracking/onnx_tracker.py` - ONNX tracker

## Troubleshooting

### ImportError: No module named 'tflite_runtime'
```bash
pip install tflite-runtime
```

### Camera not found
```bash
# Enable camera
sudo raspi-config
# Interface Options -> Camera -> Enable
```

### Low FPS
- Close other applications
- Lower camera resolution in code
- Use TFLite instead of ONNX
