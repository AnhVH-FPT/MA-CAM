"""
h2_model.py - CAM classifier with a second, finer CAM for the H2 alignment loss.

H2Model wraps the Phase-1 CamClassifier unchanged (same weights, same main head) and adds an auxiliary
CAM head (GAP -> Linear) on the stride-16 stage of the backbone, read through a forward hook:
  mobilenetv3_large  features[12]  112 channels, 16 x 16 for a 256 x 256 input
  efficientnet_b0    features[5]   112 channels, 16 x 16
  resnet50           features[6]  1024 channels (layer3), 16 x 16   (added 21/11/2026, 5090 extension E4)
The auxiliary head is trained by cross-entropy on DETACHED stride-16 features, and its weights are
detached when its CAM enters the alignment loss. Hence the backbone receives exactly the baseline
gradient when lambda = 0 (H2 with lambda = 0 reproduces the baseline run), and with lambda > 0 the only
extra signal reaching the backbone is the alignment loss.
At inference the model returns only the main logits; the explanation map is the main 8 x 8 CAM.
"""
import torch
import torch.nn as nn

from src.models.baselines.backbones import build_model

TAPS = {"mobilenetv3_large": (12, 112), "efficientnet_b0": (5, 112), "resnet50": (6, 1024)}


class H2Model(nn.Module):
    def __init__(self, backbone: str, n_classes: int = 3, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        if backbone not in TAPS:
            raise ValueError(f"H2 is defined for {list(TAPS)}, got {backbone!r}")
        self.base = build_model(backbone, n_classes, dropout, pretrained)   # identical RNG use to the baseline
        tap, ch = TAPS[backbone]
        self.aux = nn.Linear(ch, n_classes)
        self._f16 = None
        self.base.features[tap].register_forward_hook(self._keep)

    def _keep(self, module, inp, out):
        self._f16 = out

    def forward(self, x: torch.Tensor, return_maps: bool = False):
        logits, f8 = self.base(x, return_features=True)
        f16, self._f16 = self._f16, None
        if not return_maps:
            return logits
        aux_logits = self.aux(f16.detach().mean(dim=(2, 3)))
        return logits, aux_logits, f8, f16

    def cams(self, f8: torch.Tensor, f16: torch.Tensor, y: torch.Tensor):
        """True-class CAMs before ReLU: main [B,8,8] (differentiable in all weights), auxiliary [B,16,16]
        (auxiliary weights detached)."""
        c8 = self.base.cam(f8, y)
        w = self.aux.weight.detach().to(f16.dtype)
        c16 = torch.einsum("bc,bchw->bhw", w[y], f16)
        return c8, c16
