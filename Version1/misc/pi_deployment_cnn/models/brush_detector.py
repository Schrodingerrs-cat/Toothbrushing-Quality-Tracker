"""
Custom CNN for toothbrush detection.
ResNet-inspired backbone with detection head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class ConvBlock(nn.Module):
    """Basic convolutional block with BatchNorm and ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Residual block with skip connection"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class ToothbrushDetector(nn.Module):
    """
    Single-object detector for toothbrush.

    Architecture:
    - ResNet18 backbone (pretrained on ImageNet)
    - Feature pyramid network
    - Detection head (bbox regression + confidence)

    Output:
    - Bounding box: (x_center, y_center, width, height) normalized to [0, 1]
    - Confidence: probability that toothbrush is present
    """

    def __init__(self, pretrained=True, img_size=416):
        super().__init__()

        self.img_size = img_size

        # Backbone: ResNet18 (pretrained on ImageNet)
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1
            resnet = resnet18(weights=weights)
        else:
            resnet = resnet18(weights=None)

        # Extract feature extractor (remove FC layers)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        # Feature dimension from ResNet18 is 512
        backbone_out_channels = 512

        # Additional feature refinement
        self.refine = nn.Sequential(
            ResidualBlock(backbone_out_channels),
            ResidualBlock(backbone_out_channels),
        )

        # Detection head
        # Predicts: [x_center, y_center, width, height, confidence]
        self.detector = nn.Sequential(
            ConvBlock(backbone_out_channels, 256),
            nn.AdaptiveAvgPool2d(1),  # Global average pooling
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 5),  # 4 bbox coords + 1 confidence
        )

        # Initialize detection head
        self._initialize_detection_head()

    def _initialize_detection_head(self):
        """Initialize detection head with reasonable defaults"""
        for m in self.detector.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, 3, H, W)

        Returns:
            predictions: Tensor of shape (B, 5)
                [:, 0:4]: bounding box [x_center, y_center, width, height] (normalized)
                [:, 4]: confidence score (sigmoid applied)
        """
        # Extract features
        features = self.backbone(x)  # (B, 512, H/32, W/32)

        # Refine features
        features = self.refine(features)  # (B, 512, H/32, W/32)

        # Detection
        predictions = self.detector(features)  # (B, 5)

        # Apply activations
        # Bbox coordinates: sigmoid to keep in [0, 1]
        predictions[:, :4] = torch.sigmoid(predictions[:, :4])

        # Confidence: sigmoid
        predictions[:, 4] = torch.sigmoid(predictions[:, 4])

        return predictions

    def predict(self, x, confidence_threshold=0.5):
        """
        Inference with confidence thresholding.

        Returns:
            List of detections, one per image in batch.
            Each detection is a dict with keys:
                - 'box': [x_center, y_center, width, height] or None
                - 'confidence': float or 0.0
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(x)

        detections = []
        for pred in predictions:
            bbox = pred[:4].cpu().numpy()
            conf = pred[4].item()

            if conf >= confidence_threshold:
                detections.append({
                    'box': bbox,
                    'confidence': conf
                })
            else:
                detections.append({
                    'box': None,
                    'confidence': 0.0
                })

        return detections


class DetectionLoss(nn.Module):
    """
    Combined loss for object detection:
    - L1 loss for bounding box regression
    - BCE loss for confidence
    """

    def __init__(self, lambda_box=5.0, lambda_conf=1.0):
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_conf = lambda_conf

    def forward(self, predictions, targets):
        """
        Args:
            predictions: Tensor of shape (B, 5) from model
            targets: List of dicts with keys 'boxes' and 'labels'

        Returns:
            loss: scalar tensor
            loss_dict: dict with individual loss components
        """
        device = predictions.device
        batch_size = predictions.shape[0]

        # Separate predictions
        pred_boxes = predictions[:, :4]  # (B, 4)
        pred_conf = predictions[:, 4]    # (B,)

        # Prepare ground truth
        gt_boxes = []
        gt_has_object = []

        for target in targets:
            if len(target['boxes']) > 0:
                # Take first box (single object detection)
                gt_boxes.append(target['boxes'][0])
                gt_has_object.append(1.0)
            else:
                # No object in this image
                gt_boxes.append(torch.zeros(4))
                gt_has_object.append(0.0)

        gt_boxes = torch.stack(gt_boxes).to(device)  # (B, 4)
        gt_has_object = torch.tensor(gt_has_object, dtype=torch.float32).to(device)  # (B,)

        # Bounding box loss (only for images with objects)
        box_loss = F.l1_loss(pred_boxes, gt_boxes, reduction='none')  # (B, 4)
        box_loss = (box_loss.mean(dim=1) * gt_has_object).sum() / (gt_has_object.sum() + 1e-6)

        # Confidence loss (BCE)
        conf_loss = F.binary_cross_entropy(pred_conf, gt_has_object, reduction='mean')

        # Total loss
        total_loss = self.lambda_box * box_loss + self.lambda_conf * conf_loss

        loss_dict = {
            'loss': total_loss.item(),
            'box_loss': box_loss.item(),
            'conf_loss': conf_loss.item(),
        }

        return total_loss, loss_dict


def test_model():
    """Test model architecture"""
    model = ToothbrushDetector(pretrained=False, img_size=416)

    # Test forward pass
    dummy_input = torch.randn(4, 3, 416, 416)
    output = model(dummy_input)

    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output sample: {output[0]}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Test loss
    loss_fn = DetectionLoss()

    # Create dummy targets
    targets = [
        {'boxes': torch.tensor([[0.5, 0.5, 0.2, 0.3]]), 'labels': torch.tensor([0])},
        {'boxes': torch.tensor([[0.3, 0.4, 0.15, 0.25]]), 'labels': torch.tensor([0])},
        {'boxes': torch.tensor([]), 'labels': torch.tensor([])},  # No object
        {'boxes': torch.tensor([[0.6, 0.7, 0.1, 0.2]]), 'labels': torch.tensor([0])},
    ]

    loss, loss_dict = loss_fn(output, targets)
    print(f"\nLoss: {loss.item():.4f}")
    print(f"Loss components: {loss_dict}")


if __name__ == '__main__':
    test_model()
