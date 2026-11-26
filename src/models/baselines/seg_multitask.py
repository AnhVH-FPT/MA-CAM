"""
seg_multitask.py - multi-task control for the 5090 extension (amendment 02c, experiment E3): the same CAM
classifier plus a light segmentation decoder that learns tumorMask from the shared backbone.

    L = L_CE + lambda_t * (BCE(seg, M) + soft-Dice(seg, M)),   M = tumorMask area-averaged to 32 x 32

Unlike MA-CAM, the mask supervises a SEPARATE decoder; the classifier and its CAM receive the mask signal only
through the shared backbone features. Answers "why not simply segment the tumour as an auxiliary task?".
Decoder (FPN-lite, ~0.1 M parameters for width 64): 1x1 projections of the 8 x 8 final feature map and of the
stride-16 tap (same taps as H2Model), summed at 16 x 16, conv3x3-BN-ReLU, x2 upsampling, conv3x3-BN-ReLU,
1x1 -> one logit map at 32 x 32. At inference the model returns only the class logits (decoder unused); the
explanation scored in every table is the main-head CAM, exactly as for the other models (model.base).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.baselines.backbones import build_model
from src.models.h2.h2_model import TAPS

SEG_SIZE = 32


def _cbr(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class SegMultiTask(nn.Module):
    def __init__(self, backbone: str, n_classes: int = 3, dropout: float = 0.2, pretrained: bool = True,
                 width: int = 64):
        super().__init__()
        if backbone not in TAPS:
            raise ValueError(f"multi-task model is defined for {list(TAPS)}, got {backbone!r}")
        self.base = build_model(backbone, n_classes, dropout, pretrained)
        tap, ch16 = TAPS[backbone]
        ch8 = self.base.head.fc.in_features
        self.p8, self.p16 = nn.Conv2d(ch8, width, 1), nn.Conv2d(ch16, width, 1)
        self.d16, self.d32 = _cbr(width, width), _cbr(width, width)
        self.out = nn.Conv2d(width, 1, 1)
        self._f16 = None
        self.base.features[tap].register_forward_hook(self._keep)

    def _keep(self, module, inp, out):
        self._f16 = out

    def forward(self, x: torch.Tensor, return_maps: bool = False):
        logits, f8 = self.base(x, return_features=True)
        f16, self._f16 = self._f16, None
        if not return_maps:
            return logits
        y = self.p16(f16) + F.interpolate(self.p8(f8), size=f16.shape[-2:], mode="nearest")
        y = self.d16(y)
        y = self.d32(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        return logits, self.out(y).squeeze(1)


def seg_loss(seg_logits: torch.Tensor, tumor: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """seg_logits [B,h,w], tumor bool/float [B,1,H,W] -> BCE + soft Dice (mean over the batch)."""
    tgt = F.adaptive_avg_pool2d(tumor.float(), seg_logits.shape[-2:]).squeeze(1)
    s = seg_logits.float()
    bce = F.binary_cross_entropy_with_logits(s, tgt)
    p = torch.sigmoid(s)
    dice = 1 - (2 * (p * tgt).sum((1, 2)) + eps) / (p.sum((1, 2)) + tgt.sum((1, 2)) + eps)
    return bce + dice.mean()


@torch.no_grad()
def seg_dice(model, data, idx, amp_dtype=torch.bfloat16, batch_size: int = 64) -> float:
    """Mean Dice of the decoder (sigmoid > 0.5, upsampled to 256 x 256) against tumorMask over the slices idx."""
    model.eval()
    out = []
    for s in range(0, len(idx), batch_size):
        x, _, t, _ = data.batch(idx[s:s + batch_size])
        with torch.autocast("cuda", dtype=amp_dtype):
            _, sg = model(x.contiguous(memory_format=torch.channels_last), return_maps=True)
        p = F.interpolate(sg.float().unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False) > 0
        t = t.bool()
        inter = (p & t).flatten(1).sum(1).float()
        out.append((2 * inter / (p.flatten(1).sum(1) + t.flatten(1).sum(1)).clamp_min(1)).cpu())
    return float(torch.cat(out).mean())
