"""
v3 DetectionLoss: Focal loss for confidence + CIoU loss for bbox.
Replaces v2's plain BCE + L1 to improve precision and bbox quality.
"""
import torch
import torch.nn.functional as F
import math


def _focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """
    Binary focal loss. Down-weights easy negatives to focus on hard cases.
    pred: sigmoid-activated confidence in [0,1]
    target: ground-truth labels (with optional label smoothing already applied)
    """
    # Clamp for numerical stability
    pred = pred.clamp(1e-6, 1 - 1e-6)
    bce = -(target * torch.log(pred) + (1 - target) * torch.log(1 - pred))
    # p_t = pred where target=1, (1-pred) where target=0
    p_t = pred * target + (1 - pred) * (1 - target)
    focal_weight = (1 - p_t) ** gamma
    # alpha weighting: alpha for positives, (1-alpha) for negatives
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    return (alpha_t * focal_weight * bce).mean()


def _ciou_loss(pred_boxes, gt_boxes, eps=1e-7):
    """
    Complete IoU loss for normalized center-format boxes [cx, cy, w, h].
    All values expected in [0, 1].
    Returns scalar loss (1 - CIoU), averaged over batch.
    """
    # Convert center format to corner format
    pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
    pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
    pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
    pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2

    gt_x1 = gt_boxes[:, 0] - gt_boxes[:, 2] / 2
    gt_y1 = gt_boxes[:, 1] - gt_boxes[:, 3] / 2
    gt_x2 = gt_boxes[:, 0] + gt_boxes[:, 2] / 2
    gt_y2 = gt_boxes[:, 1] + gt_boxes[:, 3] / 2

    # Intersection
    inter_x1 = torch.max(pred_x1, gt_x1)
    inter_y1 = torch.max(pred_y1, gt_y1)
    inter_x2 = torch.min(pred_x2, gt_x2)
    inter_y2 = torch.min(pred_y2, gt_y2)
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Union
    pred_area = (pred_x2 - pred_x1).clamp(min=0) * (pred_y2 - pred_y1).clamp(min=0)
    gt_area = (gt_x2 - gt_x1).clamp(min=0) * (gt_y2 - gt_y1).clamp(min=0)
    union_area = pred_area + gt_area - inter_area + eps

    iou = inter_area / union_area

    # Enclosing box
    enclose_x1 = torch.min(pred_x1, gt_x1)
    enclose_y1 = torch.min(pred_y1, gt_y1)
    enclose_x2 = torch.max(pred_x2, gt_x2)
    enclose_y2 = torch.max(pred_y2, gt_y2)

    # Distance between centers
    pred_cx = (pred_x1 + pred_x2) / 2
    pred_cy = (pred_y1 + pred_y2) / 2
    gt_cx = (gt_x1 + gt_x2) / 2
    gt_cy = (gt_y1 + gt_y2) / 2
    center_dist_sq = (pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2

    # Diagonal of enclosing box
    enclose_diag_sq = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + eps

    # Aspect ratio consistency term
    pred_w = (pred_x2 - pred_x1).clamp(min=eps)
    pred_h = (pred_y2 - pred_y1).clamp(min=eps)
    gt_w = (gt_x2 - gt_x1).clamp(min=eps)
    gt_h = (gt_y2 - gt_y1).clamp(min=eps)
    v = (4 / (math.pi ** 2)) * (torch.atan(gt_w / gt_h) - torch.atan(pred_w / pred_h)) ** 2
    with torch.no_grad():
        alpha_ciou = v / (1 - iou + v + eps)

    ciou = iou - (center_dist_sq / enclose_diag_sq) - alpha_ciou * v
    return (1 - ciou).mean()


class DetectionLoss(torch.nn.Module):
    def __init__(
        self,
        lambda_box=5.0,
        lambda_conf=3.0,
        use_focal=True,
        focal_alpha=0.25,
        focal_gamma=2.0,
        use_ciou=True,
        label_smoothing=0.0,
    ):
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_conf = lambda_conf
        self.use_focal = use_focal
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.use_ciou = use_ciou
        self.label_smoothing = label_smoothing

    def forward(self, predictions, targets):
        # predictions: (B, 5)  [x,y,w,h,conf]  all sigmoid-activated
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

        # --- Bbox loss (only for positive samples) ---
        num_pos = gt_has.sum().clamp(min=1)
        if self.use_ciou and num_pos > 0:
            # Mask to positive samples only
            pos_mask = gt_has.bool()
            if pos_mask.any():
                box_loss = _ciou_loss(pred_boxes[pos_mask], gt_boxes[pos_mask])
            else:
                box_loss = torch.tensor(0.0, device=device)
        else:
            box_loss = F.l1_loss(pred_boxes, gt_boxes, reduction="none").mean(dim=1)
            box_loss = (box_loss * gt_has).sum() / (num_pos + 1e-6)

        # --- Confidence loss with optional label smoothing and focal loss ---
        conf_target = gt_has.clone()
        if self.label_smoothing > 0:
            conf_target = conf_target * (1 - self.label_smoothing) + (1 - conf_target) * self.label_smoothing

        if self.use_focal:
            conf_loss = _focal_loss(pred_conf, conf_target, alpha=self.focal_alpha, gamma=self.focal_gamma)
        else:
            conf_loss = F.binary_cross_entropy(pred_conf, conf_target, reduction="mean")

        total = self.lambda_box * box_loss + self.lambda_conf * conf_loss
        return total, {
            "loss": total.item(),
            "box_loss": box_loss.item(),
            "conf_loss": conf_loss.item(),
        }
