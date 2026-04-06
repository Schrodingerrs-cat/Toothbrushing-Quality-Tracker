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
