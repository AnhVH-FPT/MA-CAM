"""
augment.py - anatomically plausible GPU augmentation (plan section 5.3), applied per batch.

Geometric, identical warp for image, tumour mask and head mask:
  horizontal flip p = 0.5, rotation +-10 deg, isotropic scale 0.9-1.1, translation +-8 % per axis.
  No vertical flip.
Photometric, image only: gamma 0.8-1.25 (log-uniform), contrast x(0.9-1.1) around the slice mean,
  brightness +-0.10.
All random numbers come from torch's CUDA generator, whose state is checkpointed.
"""
import math

import torch
import torch.nn.functional as F

ROT_DEG, SCALE, TRANS, HFLIP = 10.0, (0.9, 1.1), 0.08, 0.5
GAMMA, CONTRAST, BRIGHT = (0.8, 1.25), (0.9, 1.1), 0.10


def _u(n, lo, hi, device):
    return torch.empty(n, device=device).uniform_(lo, hi)


def random_affine(n: int, device) -> torch.Tensor:
    """Inverse affine maps (output -> input coordinates) for F.affine_grid, shape [n,2,3]."""
    a = _u(n, -ROT_DEG, ROT_DEG, device) * math.pi / 180
    s = _u(n, *SCALE, device)
    tx, ty = _u(n, -TRANS, TRANS, device) * 2, _u(n, -TRANS, TRANS, device) * 2   # normalised coords span 2
    flip = torch.where(torch.rand(n, device=device) < HFLIP, -1.0, 1.0)
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    return torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                        torch.stack([sin * flip, cos, ty], 1)], 1)


def _warp(x, theta, mode):
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode="zeros", align_corners=False)


@torch.no_grad()
def augment(x, tumor=None, head=None):
    """x float [B,1,H,W] in [0,1]; masks bool [B,1,H,W] or None -> augmented (x, tumor, head)."""
    b, dev = x.shape[0], x.device
    theta = random_affine(b, dev)
    x = _warp(x, theta, "bilinear")
    tumor = _warp(tumor.float(), theta, "nearest") > 0.5 if tumor is not None else None
    head = _warp(head.float(), theta, "nearest") > 0.5 if head is not None else None
    shp = (b, 1, 1, 1)
    gamma = torch.exp(_u(b, math.log(GAMMA[0]), math.log(GAMMA[1]), dev)).view(shp)
    x = x.clamp_min(1e-6) ** gamma
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * _u(b, *CONTRAST, dev).view(shp) + mean + _u(b, -BRIGHT, BRIGHT, dev).view(shp)
    return x.clamp_(0, 1), tumor, head
