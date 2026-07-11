"""
Evaluate trained model on test set.
Compute metrics: precision, recall, mAP, IoU.
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import json
import sys

# Fix import paths
sys.path.append(str(Path(__file__).parent.parent))

from models.brush_detector import ToothbrushDetector
from preprocessing.dataset import ToothbrushDataset, collate_fn
from torch.utils.data import DataLoader


def compute_iou(box1, box2):
    """
    Compute IoU between two boxes in format [x_center, y_center, width, height].
    All values are normalized to [0, 1].
    """
    # Convert to corner format
    def to_corners(box):
        x, y, w, h = box
        x1 = x - w/2
        y1 = y - h/2
        x2 = x + w/2
        y2 = y + h/2
        return x1, y1, x2, y2

    x1_1, y1_1, x2_1, y2_1 = to_corners(box1)
    x1_2, y1_2, x2_2, y2_2 = to_corners(box2)

    # Intersection
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    # Union
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    iou = inter_area / (union_area + 1e-6)

    return iou


class Evaluator:
    def __init__(self, model, test_loader, device, iou_threshold=0.5, conf_threshold=0.5):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold

    def evaluate(self):
        """
        Evaluate model on test set.

        Returns:
            metrics: dict with precision, recall, mAP, average IoU
        """
        self.model.eval()

        all_ious = []
        true_positives = 0
        false_positives = 0
        false_negatives = 0

        with torch.no_grad():
            for images, targets in tqdm(self.test_loader, desc='Evaluating'):
                images = images.to(self.device)

                predictions = self.model(images)

                for pred, target in zip(predictions, targets):
                    pred_box = pred[:4].cpu().numpy()
                    pred_conf = pred[4].item()

                    has_gt = len(target['boxes']) > 0

                    if has_gt:
                        gt_box = target['boxes'][0].numpy()

                        if pred_conf >= self.conf_threshold:
                            # Model detected something
                            iou = compute_iou(pred_box, gt_box)
                            all_ious.append(iou)

                            if iou >= self.iou_threshold:
                                true_positives += 1
                            else:
                                false_positives += 1
                        else:
                            # Model didn't detect, but GT exists
                            false_negatives += 1
                    else:
                        # No GT object
                        if pred_conf >= self.conf_threshold:
                            false_positives += 1

        # Compute metrics
        precision = true_positives / (true_positives + false_positives + 1e-6)
        recall = true_positives / (true_positives + false_negatives + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        avg_iou = np.mean(all_ious) if all_ious else 0.0

        metrics = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'average_iou': avg_iou,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
        }

        return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate toothbrush detector')

    parser.add_argument('--test_images', type=str, required=True)
    parser.add_argument('--test_annotations', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--img_size', type=int, default=416)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--iou_threshold', type=float, default=0.5)
    parser.add_argument('--conf_threshold', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)

    # Load model
    model = ToothbrushDetector(pretrained=False, img_size=args.img_size)
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from: {args.checkpoint}")

    # Create test dataset
    test_dataset = ToothbrushDataset(
        args.test_images,
        args.test_annotations,
        img_size=args.img_size,
        is_training=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn
    )

    print(f"Test dataset: {len(test_dataset)} images")
    print("="*60 + "\n")

    # Evaluate
    evaluator = Evaluator(
        model, test_loader, args.device,
        iou_threshold=args.iou_threshold,
        conf_threshold=args.conf_threshold
    )

    metrics = evaluator.evaluate()

    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Precision:  {metrics['precision']:.4f}")
    print(f"Recall:     {metrics['recall']:.4f}")
    print(f"F1 Score:   {metrics['f1']:.4f}")
    print(f"Avg IoU:    {metrics['average_iou']:.4f}")
    print(f"\nTrue Positives:  {metrics['true_positives']}")
    print(f"False Positives: {metrics['false_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    print("="*60 + "\n")

    # Save results
    # Save results
    output_path = Path(args.checkpoint).parent / 'evaluation_results.json'

    # Convert numpy types to Python types for JSON
    metrics_json = {
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1': float(metrics['f1']),
        'average_iou': float(metrics['average_iou']),
        'true_positives': int(metrics['true_positives']),
        'false_positives': int(metrics['false_positives']),
        'false_negatives': int(metrics['false_negatives']),
    }

    with open(output_path, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == '__main__':
    main()
