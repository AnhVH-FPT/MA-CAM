"""
faithfulness.py - does the model actually USE the region its explanation points at? (plan sections 6.2, 8.2; RQ2)

  harmonic_inpaint      fill a region from its surroundings (iterated 4-neighbour averaging = discrete Laplace
                        equation), so the removed region gets no edges and keeps the local intensity level
  background_region     a region of the SAME shape and area as the tumour, translated to a random position
                        inside the head mask that does not touch the tumour dilated by 8 px (seeded per slice)
  intervention_dp       Delta p = p_y(original) - p_y(region inpainted), for the tumour and for the background region
  deletion_insertion    RISE-style curves [REF-43]: pixels ranked by the map; deletion replaces the top-ranked
                        pixels by 0 (= background), insertion starts from a strongly blurred slice and restores
                        them; 20 steps of 5 %; AUC = trapezoid mean of p_y over the 21 points
  randomize_top         cascading parameter randomisation [REF-41]: re-initialise the head, then growing
                        top fractions of the feature extractor
  spearman / ssim       similarity between the original and the randomised map
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.h2.align_loss import dilate
from src.xai.methods.attributions import core


@torch.no_grad()
def harmonic_inpaint(x: torch.Tensor, region: torch.Tensor, iters: int = 300) -> torch.Tensor:
    """x [B,1,H,W], region bool [B,1,H,W] -> x with the region filled from its border."""
    r = region.float()
    k = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4
    out = x * (1 - r)
    # initialise with the mean of the 6-px ring around the region (fast convergence)
    ring = dilate(region, 6) - r
    ring_mean = (x * ring).sum(dim=(1, 2, 3), keepdim=True) / ring.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1)
    out = out + r * ring_mean
    for _ in range(iters):
        out = x * (1 - r) + r * F.conv2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), k)
    return out


def background_region(tumor: np.ndarray, head: np.ndarray, rng: np.random.Generator, tries: int = 400):
    """tumor, head bool [H,W] -> bool [H,W] same-shape region inside the head, away from the tumour."""
    h, w = tumor.shape
    ys, xs = np.nonzero(tumor)
    if len(ys) == 0:
        return np.zeros_like(tumor)
    t = torch.from_numpy(tumor)[None, None]
    forbid = dilate(t, 8)[0, 0].numpy() > 0.5
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    best, best_in = None, -1.0
    for _ in range(tries):
        dy = rng.integers(-y0, h - y1)
        dx = rng.integers(-x0, w - x1)
        ny, nx = ys + dy, xs + dx
        if forbid[ny, nx].any():
            continue
        inside = head[ny, nx].mean()
        if inside > best_in:
            best, best_in = (ny, nx), inside
        if inside >= 0.999:
            break
    out = np.zeros_like(tumor)
    if best is not None:
        out[best] = True
    return out


@torch.no_grad()
def p_true(model, x, y, amp_dtype=torch.bfloat16):
    with torch.autocast("cuda", dtype=amp_dtype):
        lg = model(x)
    return F.softmax(lg.float(), 1).gather(1, y[:, None]).squeeze(1)


@torch.no_grad()
def blur(x: torch.Tensor, sigma: float = 12.0) -> torch.Tensor:
    r = int(3 * sigma)
    g = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))


@torch.no_grad()
def deletion_insertion(model, x, y, sal: torch.Tensor, steps: int = 20):
    """sal [B,H,W] -> (deletion AUC [B], insertion AUC [B], deletion curve [B,steps+1], insertion curve)."""
    b, _, h, w = x.shape
    n = h * w
    order = torch.argsort(sal.reshape(b, -1) + 1e-9 * torch.rand_like(sal.reshape(b, -1)), dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(n, device=x.device).expand(b, -1))
    rank = rank.view(b, 1, h, w)
    xb = blur(x)
    dels, ins = [], []
    for s in range(steps + 1):
        k = round(n * s / steps)
        top = (rank < k).to(x.dtype)
        dels.append(p_true(model, x * (1 - top), y))
        ins.append(p_true(model, xb * (1 - top) + x * top, y))
    d, i = torch.stack(dels, 1), torch.stack(ins, 1)
    auc = lambda c: (c[:, 1:] + c[:, :-1]).sum(1) / (2 * steps)   # noqa: E731
    return auc(d), auc(i), d, i


def randomize_top(model, level: str):
    """Copy of `model` with re-initialised parameters: 'head' | 'top25' | 'top50' | 'all' (cascading)."""
    if hasattr(model, "_f16"):          # H2Model keeps the last stride-16 activation from its hook
        model._f16 = None
    m = copy.deepcopy(model)
    c = core(m)
    gen = torch.Generator().manual_seed(1234)

    def reinit(mod):
        for p in mod.modules():
            if isinstance(p, (nn.Conv2d, nn.Linear)):
                with torch.no_grad():
                    p.weight.copy_(torch.randn(p.weight.shape, generator=gen).to(p.weight.device) * p.weight.std().clamp_min(1e-3))
                    if p.bias is not None:
                        p.bias.zero_()

    reinit(c.head)
    if hasattr(m, "aux"):
        reinit(m.aux)
    feats = list(c.features.children())
    frac = {"head": 0.0, "top25": 0.25, "top50": 0.5, "all": 1.0}[level]
    for blk in feats[len(feats) - int(round(frac * len(feats))):]:
        reinit(blk)
    return m


def spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rank correlation per map, a, b [B,H,W]."""
    ra = torch.argsort(torch.argsort(a.reshape(len(a), -1), 1), 1).float()
    rb = torch.argsort(torch.argsort(b.reshape(len(b), -1), 1), 1).float()
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-12)


def ssim(a: torch.Tensor, b: torch.Tensor, win: int = 11) -> torch.Tensor:
    """SSIM per map after min-max normalisation of each map, a, b [B,H,W]."""
    def nrm(m):
        m = m - m.amin(dim=(1, 2), keepdim=True)
        return (m / m.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)).unsqueeze(1)
    a, b = nrm(a), nrm(b)
    mu = lambda z: F.avg_pool2d(z, win, 1, win // 2)            # noqa: E731
    ma, mb = mu(a), mu(b)
    va, vb, cov = mu(a * a) - ma ** 2, mu(b * b) - mb ** 2, mu(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return s.mean(dim=(1, 2, 3))
