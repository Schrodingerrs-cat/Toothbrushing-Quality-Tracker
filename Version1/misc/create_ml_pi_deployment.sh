#!/bin/bash

echo "Creating ML Raspberry Pi deployment package..."

# Clean up
rm -rf pi_ml_deployment
mkdir -p pi_ml_deployment

echo "Copying files..."

# Core files
mkdir -p pi_ml_deployment/core
cp core/__init__.py pi_ml_deployment/core/
cp core/brushing_session.py pi_ml_deployment/core/

# Tracking files
mkdir -p pi_ml_deployment/tracking
cp tracking/__init__.py pi_ml_deployment/tracking/
cp tracking/onnx_tracker.py pi_ml_deployment/tracking/
cp tracking/tflite_tracker.py pi_ml_deployment/tracking/

# Runner
cp run_pi_ml.py pi_ml_deployment/

# Models
mkdir -p pi_ml_deployment/models

# Check which models exist
if [ -f "models/brush_detector.onnx" ]; then
    cp models/brush_detector.onnx pi_ml_deployment/models/
    echo "✓ Copied ONNX model"
else
    echo "⚠ ONNX model not found - run: python3 models/export_to_onnx.py"
fi

if [ -f "models/brush_detector.tflite" ]; then
    cp models/brush_detector.tflite pi_ml_deployment/models/
    echo "✓ Copied TFLite model"
else
    echo "⚠ TFLite model not found (optional)"
fi

# Installation scripts
cat > pi_ml_deployment/install_onnx.sh << 'ONNX_INSTALL'
#!/bin/bash
echo "Installing ONNX Runtime for Pi..."
pip3 install onnxruntime --break-system-packages
echo "✓ ONNX Runtime installed"
ONNX_INSTALL

cat > pi_ml_deployment/install_tflite.sh << 'TFLITE_INSTALL'
#!/bin/bash
echo "Installing TensorFlow Lite for Pi..."
sudo apt update
sudo apt install -y python3-tensorflow
echo "✓ TensorFlow Lite installed"
TFLITE_INSTALL

chmod +x pi_ml_deployment/install_onnx.sh
chmod +x pi_ml_deployment/install_tflite.sh

# README
cat > pi_ml_deployment/README.md << 'README_EOF'
# ML Deployment for Raspberry Pi

Your trained CNN model running on Pi Zero 2 W!

## Quick Start (ONNX - Recommended)
```bash
cd ~/pi_ml_deployment

# Install ONNX Runtime (5 minutes)
./install_onnx.sh

# Run
python3 run_pi_ml.py
```

## Alternative: TensorFlow Lite (Faster but harder to install)
```bash
# Install TFLite (10 minutes)
./install_tflite.sh

# Run
python3 run_pi_ml.py --runtime tflite
```

## Controls
- SPACE: Start/Stop session
- 'q': Quit
- 'r': Reset tracker

## Performance
- CNN detection: ~3-5 FPS (ONNX) or ~8-12 FPS (TFLite)
- Template tracking: ~15 FPS
- Overall: Smooth experience (CNN runs every 60 frames)

## Troubleshooting

### ONNX Installation Fails
```bash
# Try with --no-cache-dir
pip3 install onnxruntime --no-cache-dir --break-system-packages
```

### TFLite Installation Fails
```bash
# Update system first
sudo apt update && sudo apt upgrade -y
```

### Camera Not Found
```bash
# Check camera
vcgencmd get_camera

# Enable camera in raspi-config
sudo raspi-config
# Interface Options -> Camera -> Enable
```

### Low FPS
- Reduce detection_interval in run_pi_ml.py (line 100)
- Lower camera resolution further
- Close other applications

## Model Info
- Input: 416x416 RGB
- Output: [x_center, y_center, width, height, confidence]
- Format: ONNX (44MB) or TFLite (if available)
README_EOF

# Compress
tar -czf pi_ml_deployment.tar.gz pi_ml_deployment/

# Show results
SIZE=$(du -h pi_ml_deployment.tar.gz | cut -f1)

echo ""
echo "="*60
echo "✓ ML Deployment Package Created"
echo "="*60
echo "Package: pi_ml_deployment.tar.gz"
echo "Size: $SIZE"
echo ""

# Check what's included
echo "Contents:"
if [ -f "pi_ml_deployment/models/brush_detector.onnx" ]; then
    ONNX_SIZE=$(du -h pi_ml_deployment/models/brush_detector.onnx | cut -f1)
    echo "  ✓ ONNX model ($ONNX_SIZE)"
fi

if [ -f "pi_ml_deployment/models/brush_detector.tflite" ]; then
    TFLITE_SIZE=$(du -h pi_ml_deployment/models/brush_detector.tflite | cut -f1)
    echo "  ✓ TFLite model ($TFLITE_SIZE)"
fi

echo ""
echo "Deploy to Pi:"
echo "  1. scp pi_ml_deployment.tar.gz pi@raspberrypi.local:~"
echo "  2. ssh pi@raspberrypi.local"
echo "  3. tar -xzf pi_ml_deployment.tar.gz"
echo "  4. cd pi_ml_deployment"
echo "  5. ./install_onnx.sh"
echo "  6. python3 run_pi_ml.py"
echo ""
echo "="*60