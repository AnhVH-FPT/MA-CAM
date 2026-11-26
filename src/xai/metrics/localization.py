"""
localization.py - agreement between a CAM explanation and tumorMask (plan section 8, XAI metrics).

The explanation of every model (baseline, H2, RRR) is the same object: the main-head CAM of the TRUE
class, ReLU, bilinearly upsampled from the 8 x 8 grid to the 256 x 256 model input. All metrics are
computed on that 256 x 256 grid (the preprocessed, head-cropped slice), per slice, then averaged.

  IoU@k / Dice@k  binarise the map by keeping its k hottest pixels, k = number of tumour pixels of that
                  slice (so small pituitary tumours are not penalised by an oversized hot area)
  Pointing Game   1 if the hottest pixel lies within `tol` pixels of the tumour (tol = 8 px at 256,
                  about 15 px of the 512 x 512 original)
  EBPG            energy-based pointing game: share of the positive map energy inside the tumour
A map with no positive value scores 0 on every metric.
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.models.h2.align_loss import dilate

PG_TOL = 8


@torch.no_grad()
def cam_maps(model, x: torch.Tensor, y: torch.Tensor, amp_dtype=torch.bfloat16) -> torch.Tensor:
    """[B,1,H,W] slices -> [B,H,W] ReLU CAM of class y upsampled to the input size (float32)."""
    core = model.base if hasattr(model, "base") else model
    with torch.autocast("cuda", dtype=amp_dtype):
        _, f8 = core(x.contiguous(memory_format=torch.channels_last), return_features=True)
    cam = F.relu(core.cam(f8.float(), y).float()).unsqueeze(1)
    return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)


@torch.no_grad()
def slice_metrics(cam: torch.Tensor, tumor: torch.Tensor, tol: int | None = None) -> dict:
    """cam [B,H,W] >= 0, tumor bool [B,1,H,W] -> dict of [B] numpy arrays."""
    b = cam.shape[0]
    t = tumor.view(b, -1).float()
    c = cam.reshape(b, -1)
    k = t.sum(1).long().clamp_min(1)
    order = torch.argsort(c, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(c.shape[1], device=c.device).expand(b, -1))
    hot = (rank < k[:, None]).float() * (c > 0).float()
    inter = (hot * t).sum(1)
    iou = inter / (hot.sum(1) + t.sum(1) - inter).clamp_min(1)
    dice = 2 * inter / (hot.sum(1) + t.sum(1)).clamp_min(1)
    if tol is None:                                   # 8 px at 256 x 256, scaled with the input size (E9: 16 px)
        tol = round(PG_TOL * tumor.shape[-1] / 256)
    near = dilate(tumor, tol).view(b, -1)
    pg = near.gather(1, order[:, :1]).squeeze(1) * (c.max(1).values > 0).float()
    ebpg = (c * t).sum(1) / c.sum(1).clamp_min(1e-12)
    return {k_: v.cpu().numpy() for k_, v in {"iou": iou, "dice": dice, "pg": pg, "ebpg": ebpg}.items()}


@torch.no_grad()
def evaluate_localization(model, data, idx, amp_dtype=torch.bfloat16, batch_size: int = 64) -> dict:
    """Mean IoU@k, Dice@k, Pointing Game and EBPG of the true-class CAM over the slices idx."""
    model.eval()
    acc = {"iou": [], "dice": [], "pg": [], "ebpg": []}
    for s in range(0, len(idx), batch_size):
        x, y, t, _ = data.batch(idx[s:s + batch_size])
        m = slice_metrics(cam_maps(model, x, y, amp_dtype), t)
        for k in acc:
            acc[k].append(m[k])
    return {f"xai_{k}": float(np.concatenate(v).mean()) for k, v in acc.items()}
