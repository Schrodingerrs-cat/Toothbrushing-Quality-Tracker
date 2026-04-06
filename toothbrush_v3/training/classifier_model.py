"""
Backbones for binary toothbrush presence classification.

Reuses the same ResNet18 and MobileNetV3-Small backbones as the detector,
but with a single-logit head for presence/absence.
"""
import torch
import torch.nn as nn

try:
    from torchvision.models import resnet18, ResNet18_Weights
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
except ImportError:
    resnet18 = ResNet18_Weights = mobilenet_v3_small = MobileNet_V3_Small_Weights = None


def _resnet_backbone(pretrained: bool = True):
    if resnet18 is None:
        raise ImportError("torchvision required for ResNet18 backbone")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = resnet18(weights=weights)
    return nn.Sequential(*list(m.children())[:-2]), 512  # (B,512,H/32,W/32)


def _mobilenet_backbone(pretrained: bool = True):
    if mobilenet_v3_small is None:
        raise ImportError("torchvision required for MobileNetV3-Small backbone")
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = mobilenet_v3_small(weights=weights)
    return m.features, 576  # last channel of mobilenet_v3_small features


class ToothbrushPresenceClassifier(nn.Module):
    def __init__(self, backbone: str = "mobilenet", pretrained: bool = True, img_size: int = 224):
        super().__init__()
        self.img_size = img_size
        self.backbone_name = backbone
        if backbone == "resnet":
            self.backbone, feat_dim = _resnet_backbone(pretrained)
            if img_size != 416:
                raise ValueError("ResNet18 classifier uses img_size=416")
        elif backbone == "mobilenet":
            self.backbone, feat_dim = _mobilenet_backbone(pretrained)
            if img_size != 224:
                raise ValueError("MobileNetV3-Small classifier uses img_size=224")
        else:
            raise ValueError("backbone must be 'resnet' or 'mobilenet'")

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),  # stronger regularization to reduce overfitting
            nn.Linear(128, 1),  # single logit
        )
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        feat = self.backbone(x)
        logit = self.head(feat)  # (B,1)
        return logit

