"""
Live brushing/not-brushing classifier using the trained MobileNet/ResNet
binary model (no bounding box, no ORB/MediaPipe).

Usage (laptop webcam):
  python3 run_classifier.py \
    --checkpoint checkpoints_classifier/best_classifier.pth \
    --camera 0 \
    --grayscale \
    --threshold 0.5
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import cv2
import torch
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2

from training.classifier_model import ToothbrushPresenceClassifier


def main():
    p = argparse.ArgumentParser(description="Live binary brushing classifier (no tracking)")
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoints_classifier/best_classifier.pth",
    )
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--grayscale", action="store_true", help="Interpret input as grayscale (matches training flag)")
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold on brushing probability")
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return 1

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    backbone = ckpt.get("backbone", "mobilenet")
    img_size = int(ckpt.get("img_size", 224))

    model = ToothbrushPresenceClassifier(backbone=backbone, pretrained=False, img_size=img_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = Compose(
        [
            Resize(img_size, img_size),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    window_name = "Toothbrush v2 - Classifier"
    cv2.namedWindow(window_name)

    try:
        with torch.no_grad():
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                vis = frame.copy()
                img = frame
                if args.grayscale:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                x = transform(image=img_rgb)["image"].unsqueeze(0)
                logit = model(x).squeeze(1)
                prob = torch.sigmoid(logit).item()
                label = "BRUSHING" if prob >= args.threshold else "NOT BRUSHING"
                color = (0, 255, 0) if prob >= args.threshold else (0, 0, 255)

                text = f"{label}  p={prob:.2f}"
                cv2.putText(
                    vis,
                    text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

