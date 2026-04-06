"""
Simple annotation tool for labeling toothbrush bounding boxes.
Generates annotations in YOLO format.

Controls:
- Click and drag to draw bounding box
- 's' - Save annotation
- 'n' - Next image (without saving)
- 'q' - Quit
"""

import cv2
import numpy as np
from pathlib import Path
import json
import argparse


class BrushAnnotator:
    def __init__(self, image_dir, output_dir):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.images = sorted(list(self.image_dir.glob('*.jpg')) +
                           list(self.image_dir.glob('*.png')))

        if not self.images:
            raise ValueError(f"No images found in {image_dir}")

        self.current_idx = 0
        self.drawing = False
        self.start_point = None
        self.end_point = None

        print(f"Found {len(self.images)} images")
        print("\nControls:")
        print("  Click and drag: Draw bounding box")
        print("  's': Save annotation")
        print("  'n': Next (skip)")
        print("  'b': Back")
        print("  'q': Quit")

    def run(self):
        cv2.namedWindow('Annotate Toothbrush')
        cv2.setMouseCallback('Annotate Toothbrush', self.mouse_callback)

        while self.current_idx < len(self.images):
            self.show_image()

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_annotation()
                self.current_idx += 1
            elif key == ord('n'):
                self.current_idx += 1
                self.reset_box()
            elif key == ord('b'):
                self.current_idx = max(0, self.current_idx - 1)
                self.reset_box()

        cv2.destroyAllWindows()
        print(f"\nAnnotated {self.current_idx} images")

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)

    def show_image(self):
        if self.current_idx >= len(self.images):
            return

        img_path = self.images[self.current_idx]
        img = cv2.imread(str(img_path))

        if img is None:
            print(f"ERROR: Could not load {img_path}")
            self.current_idx += 1
            return

        display = img.copy()

        # Draw current box
        if self.start_point and self.end_point:
            cv2.rectangle(display, self.start_point, self.end_point, (0, 255, 0), 2)

        # Add text
        cv2.putText(display, f"Image {self.current_idx + 1}/{len(self.images)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(display, img_path.name,
                   (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('Annotate Toothbrush', display)

    def save_annotation(self):
        if not (self.start_point and self.end_point):
            print("No bounding box drawn - skipping")
            return

        img_path = self.images[self.current_idx]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # Convert to YOLO format (normalized center x, center y, width, height)
        x1, y1 = self.start_point
        x2, y2 = self.end_point

        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)

        center_x = (x1 + x2) / 2 / w
        center_y = (y1 + y2) / 2 / h
        bbox_w = (x2 - x1) / w
        bbox_h = (y2 - y1) / h

        # Save annotation (class_id center_x center_y width height)
        annotation_path = self.output_dir / f"{img_path.stem}.txt"
        with open(annotation_path, 'w') as f:
            f.write(f"0 {center_x:.6f} {center_y:.6f} {bbox_w:.6f} {bbox_h:.6f}\n")

        print(f"Saved: {annotation_path.name}")
        self.reset_box()

    def reset_box(self):
        self.start_point = None
        self.end_point = None


def main():
    parser = argparse.ArgumentParser(description='Annotate toothbrush bounding boxes')
    parser.add_argument('--images', type=str, required=True,
                       help='Directory containing images to annotate')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory for annotations')

    args = parser.parse_args()

    annotator = BrushAnnotator(args.images, args.output)
    annotator.run()


if __name__ == '__main__':
    main()
