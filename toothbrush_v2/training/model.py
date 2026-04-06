"""
Two backbones: ResNet18 (416) and MobileNetV3-Small (224). Same 5-value head.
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
            if img_size != 224:
                raise ValueError("MobileNetV3-Small uses img_size=224")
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
