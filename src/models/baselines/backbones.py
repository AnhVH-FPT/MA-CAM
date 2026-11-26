"""
backbones.py - the five Phase-1 baselines (plan section 6.1), ImageNet-pretrained torchvision models,
each truncated to its convolutional feature extractor and topped with the shared CamHead.

  resnet50            2048 channels      convnext_tiny       768 (+ per-pixel LayerNorm)
  efficientnet_b0     1280               mobilenetv3_large   960 (main H2 backbone)
  shufflenet_v2_x1_0  1024
"""
import torch.nn as nn
from torchvision import models as tvm

from src.models.cam_head import CamClassifier, OrigHead

BACKBONES = ("resnet50", "convnext_tiny", "efficientnet_b0", "mobilenetv3_large", "shufflenet_v2_x1_0")


class LayerNorm2d(nn.LayerNorm):
    """Channel LayerNorm applied at every pixel: keeps the head linear in the feature map (exact CAM)."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def build_backbone(name: str, pretrained: bool = True):
    w = "DEFAULT" if pretrained else None
    if name == "resnet50":
        m = tvm.resnet50(weights=w)
        return nn.Sequential(*list(m.children())[:-2]), 2048
    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=w)
        ln = LayerNorm2d(768, eps=1e-6)
        ln.load_state_dict(m.classifier[0].state_dict())      # keep the pretrained final norm
        return nn.Sequential(m.features, ln), 768
    if name == "efficientnet_b0":
        return tvm.efficientnet_b0(weights=w).features, 1280
    if name == "mobilenetv3_large":
        return tvm.mobilenet_v3_large(weights=w).features, 960
    if name == "shufflenet_v2_x1_0":
        m = tvm.shufflenet_v2_x1_0(weights=w)
        return nn.Sequential(m.conv1, m.maxpool, m.stage2, m.stage3, m.stage4, m.conv5), 1024
    raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")


def build_model(name: str, n_classes: int = 3, dropout: float = 0.2, pretrained: bool = True,
                head: str = "cam") -> CamClassifier:
    """head "cam" = shared linear CamHead (every Phase 1-2 model); "orig" = original torchvision classifier
    (ablation A0, MobileNetV3-Large only; its hidden 960 -> 1280 layer keeps the ImageNet weights)."""
    if head == "cam":
        features, channels = build_backbone(name, pretrained)
        return CamClassifier(features, channels, n_classes, dropout, name=name)
    if head == "orig" and name == "mobilenetv3_large":
        m = tvm.mobilenet_v3_large(weights="DEFAULT" if pretrained else None)
        return CamClassifier(m.features, 960, n_classes, dropout, name=name,
                             head=OrigHead(m.classifier[0], n_classes, dropout))
    raise ValueError(f"head {head!r} is not defined for backbone {name!r}")
