#!/bin/bash

echo "Creating Raspberry Pi deployment package..."

# Create deployment directory
rm -rf pi_deployment_cnn
mkdir -p pi_deployment_cnn

# Copy necessary files
echo "Copying core files..."
cp -r core pi_deployment_cnn/
cp -r tracking pi_deployment_cnn/
cp -r models pi_deployment_cnn/
cp run_pi_cnn.py pi_deployment_cnn/
cp requirements_pi_cnn.txt pi_deployment_cnn/

# Create README
cat > pi_deployment_cnn/README.md << 'EOF'
# Raspberry Pi CNN Deployment

## Installation on Pi
```bash
# Install dependencies (takes ~10 minutes)
pip3 install -r requirements_pi_cnn.txt

# Run the tracker
python3 run_pi_cnn.py
```

## Controls
- SPACEBAR: Start/Stop session
- 'q': Quit
- 'r': Reset tracker

## Performance
- CNN detection: ~2-3 FPS (slow)
- Template tracking: ~12-15 FPS (fast)
- System uses CNN every 60 frames, template in between

## Files Included
- models/checkpoints/best_model.pth - Your trained model
- models/brush_detector.py - Model architecture
- tracking/pi_cnn_tracker.py - Optimized tracker
- core/brushing_session.py - Session management
- run_pi_cnn.py - Main script
EOF

# Compress
tar -czf pi_deployment_cnn.tar.gz pi_deployment_cnn/

echo "✓ Package created: pi_deployment_cnn.tar.gz"
echo ""
echo "Package size:"
du -h pi_deployment_cnn.tar.gz
echo ""
echo "To deploy:"
echo "1. scp pi_deployment_cnn.tar.gz pi@raspberrypi.local:~"
echo "2. ssh pi@raspberrypi.local"
echo "3. tar -xzf pi_deployment_cnn.tar.gz"
echo "4. cd pi_deployment_cnn"
echo "5. pip3 install -r requirements_pi_cnn.txt"
echo "6. python3 run_pi_cnn.py"
