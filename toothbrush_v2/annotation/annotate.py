"""
Annotation tool for toothbrush bounding boxes. YOLO format.
Cleaned-up version of parent run_annotation.py.
"""
import cv2
from pathlib import Path
import argparse


class BrushAnnotator:
    def __init__(self, image_dir, output_dir):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images = sorted(
            list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.png")) + list(self.image_dir.glob("*.jpeg"))
        )
        if not self.images:
            raise ValueError(f"No images found in {image_dir}")
        self.current_idx = 0
        self.drawing = False
        self.start_point = None
        self.end_point = None
        # Keep images usable on smaller screens by downscaling for display
        self.max_display_width = 1280
        self.max_display_height = 720
        self.current_scale = 1.0  # display_size = original_size * current_scale
        print(f"Found {len(self.images)} images")
        print("Controls: Click+drag = box | s = Save | n = Next | b = Back | d = Delete (point=no brush) | q = Quit")

    def run(self):
        cv2.namedWindow("Annotate Toothbrush")
        cv2.setMouseCallback("Annotate Toothbrush", self._mouse_cb)
        while self.current_idx < len(self.images):
            self._show_image()
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                self._save_annotation()
                self.current_idx += 1
            elif key == ord("n"):
                self.current_idx += 1
                self._reset_box()
            elif key == ord("b"):
                self.current_idx = max(0, self.current_idx - 1)
                self._reset_box()
            elif key == ord("d"):
                self._save_negative()
                self.current_idx += 1
        cv2.destroyAllWindows()
        print(f"Annotated up to image index {self.current_idx}")

    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)

    def _show_image(self):
        if self.current_idx >= len(self.images):
            return
        img_path = self.images[self.current_idx]
        img = cv2.imread(str(img_path))
        if img is None:
            self.current_idx += 1
            return
        h, w = img.shape[:2]
        scale_w = self.max_display_width / w
        scale_h = self.max_display_height / h
        self.current_scale = min(scale_w, scale_h, 1.0)
        if self.current_scale < 1.0:
            display = cv2.resize(
                img,
                (int(w * self.current_scale), int(h * self.current_scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            display = img.copy()
        if self.start_point and self.end_point:
            cv2.rectangle(display, self.start_point, self.end_point, (0, 255, 0), 2)
        cv2.putText(display, f"{self.current_idx + 1}/{len(self.images)} {img_path.name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Annotate Toothbrush", display)

    def _save_annotation(self):
        if not (self.start_point and self.end_point):
            print("No box drawn - skip")
            return
        img_path = self.images[self.current_idx]
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        # Map from display coordinates back to original image coordinates
        scale = self.current_scale if self.current_scale > 0 else 1.0
        x1, y1 = self.start_point
        x2, y2 = self.end_point
        x1 = int(x1 / scale)
        x2 = int(x2 / scale)
        y1 = int(y1 / scale)
        y2 = int(y2 / scale)
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        out_path = self.output_dir / f"{img_path.stem}.txt"
        with open(out_path, "w") as f:
            f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        print(f"Saved {out_path.name}")
        self._reset_box()

    def _save_negative(self):
        """Save as negative sample (point annotation: no toothbrush)."""
        img_path = self.images[self.current_idx]
        out_path = self.output_dir / f"{img_path.stem}.txt"
        with open(out_path, "w") as f:
            f.write("0 0.5 0.5 0.0 0.0\n")
        print(f"Saved negative {out_path.name}")
        self._reset_box()

    def _reset_box(self):
        self.start_point = None
        self.end_point = None


def main():
    p = argparse.ArgumentParser(description="Annotate toothbrush bounding boxes (YOLO)")
    p.add_argument("--images", type=str, required=True, help="Directory of images")
    p.add_argument("--output", type=str, required=True, help="Output directory for .txt annotations")
    args = p.parse_args()
    BrushAnnotator(args.images, args.output).run()


if __name__ == "__main__":
    main()
