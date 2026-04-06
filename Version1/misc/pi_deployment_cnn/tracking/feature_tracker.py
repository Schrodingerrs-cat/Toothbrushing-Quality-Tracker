"""
Feature-based brush tracker.
Only initializes after high-confidence CNN detection.
Uses ORB features + color histogram for robust tracking.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.brush_detector import ToothbrushDetector


class FeatureBrushTracker:
    def __init__(
        self,
        model_path,
        device='cuda',
        cnn_confidence_threshold=0.85,  # HIGH threshold - only very confident detections
        feature_match_threshold=10,     # Minimum good feature matches
        redetection_interval=90,        # Re-detect every 3 seconds (at 30fps)
        img_size=416,
    ):
        """
        Feature-based tracker with strict CNN detection requirements.
        
        Strategy:
        1. CNN detection with HIGH confidence (>0.85) to confirm brush
        2. Extract ORB features + color histogram from confirmed region
        3. Track features frame-to-frame
        4. Re-detect only when tracking fails
        """
        # Load CNN model
        self.device = device
        self.img_size = img_size
        self.model = ToothbrushDetector(pretrained=False, img_size=img_size)
        
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"✓ Loaded CNN model (strict mode: conf > {cnn_confidence_threshold})")
        
        # Thresholds
        self.cnn_threshold = cnn_confidence_threshold
        self.min_matches = feature_match_threshold
        self.redetection_interval = redetection_interval
        
        # Tracking state
        self.is_initialized = False
        self.brush_features = None
        self.brush_descriptors = None
        self.brush_color_hist = None
        self.last_bbox = None
        self.frames_since_detection = 0
        
        # Feature detector (ORB - fast and patent-free)
        self.orb = cv2.ORB_create(nfeatures=500)
        
        # Feature matcher
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        # Statistics
        self.stats = {
            'cnn_detections': 0,
            'feature_tracks': 0,
            'tracking_failures': 0,
        }
    
    def process_frame(self, frame):
        """
        Process frame with strict detection + feature tracking.
        
        Returns:
            bbox: (x, y, w, h) or None
            confidence: float
            method: 'cnn', 'features', or 'none'
        """
        self.frames_since_detection += 1
        
        # Decision: Need CNN re-detection?
        need_cnn = (
            not self.is_initialized or
            self.frames_since_detection >= self.redetection_interval
        )
        
        if need_cnn:
            # Run CNN detection
            bbox, confidence = self._detect_with_cnn(frame)
            
            if bbox is not None and confidence >= self.cnn_threshold:
                # High confidence detection - initialize tracker
                self._initialize_tracker(frame, bbox)
                self.stats['cnn_detections'] += 1
                return bbox, confidence, 'cnn'
            else:
                # Low confidence or no detection
                self.is_initialized = False
                self.stats['tracking_failures'] += 1
                return None, confidence if bbox else 0.0, 'none'
        
        else:
            # Try feature tracking
            bbox, num_matches = self._track_with_features(frame)
            
            if bbox is not None and num_matches >= self.min_matches:
                # Feature tracking successful
                self.last_bbox = bbox
                self.stats['feature_tracks'] += 1
                confidence = min(1.0, num_matches / 50.0)  # Normalize to [0,1]
                return bbox, confidence, 'features'
            else:
                # Tracking failed - force CNN re-detection next frame
                self.is_initialized = False
                self.frames_since_detection = self.redetection_interval
                self.stats['tracking_failures'] += 1
                return None, 0.0, 'none'
    
    def _detect_with_cnn(self, frame):
        """Run CNN detection - only accept high confidence"""
        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (self.img_size, self.img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        normalized = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (normalized - mean) / std
        
        # To tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).float()
        tensor = tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            prediction = self.model(tensor)
        
        pred = prediction[0].cpu().numpy()
        x_center, y_center, width, height, confidence = pred
        
        # Convert to pixel coordinates
        x_center_px = int(x_center * w)
        y_center_px = int(y_center * h)
        width_px = int(width * w)
        height_px = int(height * h)
        
        x = max(0, x_center_px - width_px // 2)
        y = max(0, y_center_px - height_px // 2)
        width_px = min(width_px, w - x)
        height_px = min(height_px, h - y)
        
        if width_px <= 0 or height_px <= 0:
            return None, 0.0
        
        bbox = (x, y, width_px, height_px)
        return bbox, float(confidence)
    
    def _initialize_tracker(self, frame, bbox):
        """Extract features from confirmed brush detection"""
        x, y, w, h = bbox
        
        # Extract brush region
        brush_roi = frame[y:y+h, x:x+w]
        
        if brush_roi.size == 0:
            return
        
        # Extract ORB features
        gray_roi = cv2.cvtColor(brush_roi, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray_roi, None)
        
        if descriptors is None or len(keypoints) < 10:
            # Not enough features
            self.is_initialized = False
            return
        
        # Extract color histogram (for additional validation)
        hsv_roi = cv2.cvtColor(brush_roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_roi], [0, 1], None, [30, 32], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        
        # Store features
        self.brush_features = keypoints
        self.brush_descriptors = descriptors
        self.brush_color_hist = hist
        self.last_bbox = bbox
        self.is_initialized = True
        self.frames_since_detection = 0
        
        print(f"✓ Tracker initialized with {len(keypoints)} features")
    
    def _track_with_features(self, frame):
        """Track brush using ORB features + RANSAC"""
        if not self.is_initialized or self.brush_descriptors is None:
            return None, 0
        
        x, y, w, h = self.last_bbox
        
        # Define search region (2x bbox size)
        margin = max(w, h)
        x1 = max(0, x - margin // 2)
        y1 = max(0, y - margin // 2)
        x2 = min(frame.shape[1], x + w + margin // 2)
        y2 = min(frame.shape[0], y + h + margin // 2)
        
        search_region = frame[y1:y2, x1:x2]
        
        if search_region.size == 0:
            return None, 0
        
        # Detect features in search region
        gray_search = cv2.cvtColor(search_region, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray_search, None)
        
        if descriptors is None or len(keypoints) < 5:
            return None, 0
        
        # Match features
        matches = self.matcher.knnMatch(self.brush_descriptors, descriptors, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < self.min_matches:
            return None, len(good_matches)
        
        # Extract matched keypoint locations
        src_pts = np.float32([self.brush_features[m.queryIdx].pt for m in good_matches])
        dst_pts = np.float32([keypoints[m.trainIdx].pt for m in good_matches])
        
        # Find transformation with RANSAC
        try:
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if M is None:
                return None, len(good_matches)
            
            # Count inliers
            inliers = np.sum(mask)
            
            if inliers < self.min_matches:
                return None, int(inliers)
            
            # Transform bounding box corners
            h_roi, w_roi = self.last_bbox[3], self.last_bbox[2]
            corners = np.float32([[0, 0], [w_roi, 0], [w_roi, h_roi], [0, h_roi]]).reshape(-1, 1, 2)
            transformed_corners = cv2.perspectiveTransform(corners, M)
            
            # Get new bounding box
            x_coords = transformed_corners[:, 0, 0]
            y_coords = transformed_corners[:, 0, 1]
            
            new_x = int(np.min(x_coords)) + x1
            new_y = int(np.min(y_coords)) + y1
            new_w = int(np.max(x_coords) - np.min(x_coords))
            new_h = int(np.max(y_coords) - np.min(y_coords))
            
            # Sanity checks
            if new_w <= 0 or new_h <= 0 or new_w > frame.shape[1] or new_h > frame.shape[0]:
                return None, int(inliers)
            
            # Clamp to frame
            new_x = max(0, new_x)
            new_y = max(0, new_y)
            new_w = min(new_w, frame.shape[1] - new_x)
            new_h = min(new_h, frame.shape[0] - new_y)
            
            bbox = (new_x, new_y, new_w, new_h)
            
            return bbox, int(inliers)
        
        except:
            return None, len(good_matches)
    
    def reset(self):
        """Reset tracker"""
        self.is_initialized = False
        self.brush_features = None
        self.brush_descriptors = None
        self.brush_color_hist = None
        self.last_bbox = None
        self.frames_since_detection = 0
    
    def get_statistics(self):
        """Get tracking statistics"""
        total = sum(self.stats.values())
        return {
            **self.stats,
            'total_frames': total,
            'cnn_percentage': self.stats['cnn_detections'] / total * 100 if total > 0 else 0,
            'feature_percentage': self.stats['feature_tracks'] / total * 100 if total > 0 else 0,
        }