"""
v3 model: ResNet18 (416), MobileNetV3-Small (224 or 160). Same 5-value detection head.
Adds freeze/unfreeze helpers for staged fine-tuning.
"""
import torch
import torch.nn as nn

try:
    from torchvision.models import resnet18, ResNet18_Weights
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
except ImportError:
    resnet18 = ResNet18_Weights = mobilenet_v3_small = MobileNet_V3_Small_Weights = None


def _resnet_backbone(pretrained=True):
    if resnet18 is None:
        raise ImportError("torchvision required")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = resnet18(weights=weights)
    return nn.Sequential(*list(m.children())[:-2]), 512  # (B,512,H/32,W/32)


def _mobilenet_backbone(pretrained=True):
    if mobilenet_v3_small is None:
        raise ImportError("torchvision required")
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = mobilenet_v3_small(weights=weights)
    return m.features, 576  # last channel of mobilenet_v3_small features


class ToothbrushDetector(nn.Module):
    def __init__(self, backbone="resnet", pretrained=True, img_size=416):
        super().__init__()
        self.img_size = img_size
        self.backbone_name = backbone
        if backbone == "resnet":
            self.backbone, feat_dim = _resnet_backbone(pretrained)
            if img_size != 416:
                raise ValueError("ResNet18 uses img_size=416")
        elif backbone == "mobilenet":
            self.backbone, feat_dim = _mobilenet_backbone(pretrained)
            if img_size not in (224, 160):
                raise ValueError("MobileNetV3-Small uses img_size=224 or 160")
        else:
            raise ValueError("backbone must be resnet or mobilenet")
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 5),
        )
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.backbone(x)
        out = self.head(feat)
        out[:, :4] = torch.sigmoid(out[:, :4])
        out[:, 4] = torch.sigmoid(out[:, 4])
        return out

    def freeze_backbone(self):
        """Freeze all backbone parameters for head-only training."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze backbone parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_param_groups(self, head_lr, backbone_lr):
        """Return parameter groups with different LRs for optimizer."""
        return [
            {"params": self.backbone.parameters(), "lr": backbone_lr},
            {"params": self.head.parameters(), "lr": head_lr},
        ]
