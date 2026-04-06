"""
Simple color-based tracker for Pi. No neural networks.
"""
import cv2
import numpy as np

class SimpleBrushTracker:
    def __init__(self):
        self.last_bbox = None
        self.template = None
        
    def process_frame(self, frame):
        """Detect brush by color"""
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Detect bright colors (adjust these for your brush!)
        # Blue brush: (100, 150, 50) to (130, 255, 255)
        # Green brush: (40, 50, 50) to (80, 255, 255)
        # Red brush: (0, 100, 100) to (10, 255, 255)
        # Orange brush: (10, 100, 100) to (25, 255, 255)
        
        lower = np.array([10, 100, 100])  # Adjust for your brush color!
        upper = np.array([25, 255, 255])
        
        mask = cv2.inRange(hsv, lower, upper)
        
        # Clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None, 0.0, 'none'
        
        # Get largest contour
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        if area < 300:  # Minimum area
            return None, 0.0, 'none'
        
        x, y, w, h = cv2.boundingRect(largest)
        return (x, y, w, h), 1.0, 'color'
    
    def reset(self):
        pass
    
    def get_statistics(self):
        return {'detections': 0}
