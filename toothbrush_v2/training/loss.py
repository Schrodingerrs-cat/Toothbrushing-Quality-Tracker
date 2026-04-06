"""
DetectionLoss: bbox L1 + confidence BCE. Same as current.
"""
import torch
import torch.nn.functional as F


class DetectionLoss(torch.nn.Module):
    def __init__(self, lambda_box=5.0, lambda_conf=1.0):
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_conf = lambda_conf

    def forward(self, predictions, targets):
        # predictions: (B, 5)  [x,y,w,h,conf]
        # targets: list of dict with 'boxes' (N,4) and 'has_object'
        device = predictions.device
        pred_boxes = predictions[:, :4]
        pred_conf = predictions[:, 4]
        gt_boxes = []
        gt_has = []
        for t in targets:
            if t["has_object"] and t["boxes"].numel() >= 4:
                gt_boxes.append(t["boxes"][0])
                gt_has.append(1.0)
            else:
                gt_boxes.append(torch.zeros(4))
                gt_has.append(0.0)
        gt_boxes = torch.stack(gt_boxes).to(device)
        gt_has = torch.tensor(gt_has, dtype=torch.float32, device=device)
        box_loss = F.l1_loss(pred_boxes, gt_boxes, reduction="none").mean(dim=1)
        box_loss = (box_loss * gt_has).sum() / (gt_has.sum() + 1e-6)
        conf_loss = F.binary_cross_entropy(pred_conf, gt_has, reduction="mean")
        total = self.lambda_box * box_loss + self.lambda_conf * conf_loss
        return total, {"loss": total.item(), "box_loss": box_loss.item(), "conf_loss": conf_loss.item()}
