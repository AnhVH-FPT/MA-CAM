"""
mask_variants.py - alternative training masks for amendment 02d (E6, E7). Used ONLY as the alignment target of the
training loss; every evaluation still scores the CAM against the true tumorMask.

  "box"    axis-aligned bounding box of tumorMask (what a clinician draws in seconds)            E6
  "shift"  tumorMask translated to another place inside the head: same shape and area, entirely inside the
           head mask, no overlap with the tumour dilated by 30 px. The offset is drawn from a generator seeded
           by the slice id only (identical for every fold / seed / run); if no offset satisfies both rules in
           512 candidates, the candidate with the largest share inside the head among those that do not touch
           the dilated tumour is kept (counted in the returned statistics)                        E7
build(data, kind) -> (bool tensor [N, H, W] on data.device, stats dict). Deterministic, no global RNG used.
"""
import numpy as np
import torch
import torch.nn.functional as F

N_CAND = 512
GUARD = 30


def _box(t: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(t)
    for i in range(t.shape[0]):
        ys, xs = torch.nonzero(t[i], as_tuple=True)
        if len(ys):
            out[i, ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return out


def _disk(r, dev):
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
    return ((yy ** 2 + xx ** 2) <= r * r).float().view(1, 1, 2 * r + 1, 2 * r + 1).to(dev)


def _shift(t: torch.Tensor, head: torch.Tensor, slice_id: np.ndarray, dev):
    n, hgt, wid = t.shape
    out = torch.zeros_like(t)
    disk = _disk(GUARD, dev)
    n_fallback, n_empty = 0, 0
    for i in range(n):
        ys, xs = torch.nonzero(t[i], as_tuple=True)
        if not len(ys):
            n_empty += 1
            continue
        guard = F.conv2d(t[i].float()[None, None], disk, padding=GUARD)[0, 0] > 0.5
        rng = np.random.default_rng([20261121, int(slice_id[i])])
        dy = torch.as_tensor(rng.integers(-hgt + 1, hgt, N_CAND), device=dev)
        dx = torch.as_tensor(rng.integers(-wid + 1, wid, N_CAND), device=dev)
        yy, xx = ys[None] + dy[:, None], xs[None] + dx[:, None]                    # [C, P]
        valid = (yy >= 0) & (yy < hgt) & (xx >= 0) & (xx < wid)
        yc, xc = yy.clamp(0, hgt - 1), xx.clamp(0, wid - 1)
        inside = (head[i][yc, xc] & valid).float().mean(1)                       # share inside the head
        touch = (guard[yc, xc] & valid).any(1)
        ok = (inside == 1) & ~touch
        if ok.any():
            c = int(torch.nonzero(ok)[0])
        else:
            n_fallback += 1
            score = torch.where(touch, torch.full_like(inside, -1.0), inside)
            c = int(score.argmax())
        keep = valid[c]
        out[i, yy[c][keep], xx[c][keep]] = True
    return out, {"n_fallback": n_fallback, "n_empty": n_empty}


@torch.no_grad()
def build(data, kind: str):
    t = data.tumor.bool()
    if kind == "box":
        m = _box(t)
        return m, {"area_ratio_mean": float((m.flatten(1).sum(1) / t.flatten(1).sum(1).clamp_min(1)).mean())}
    if kind == "shift":
        m, st = _shift(t, data.head.bool(), data.slice_id, t.device)
        st["overlap_with_tumour"] = float((m & t).flatten(1).any(1).float().mean())
        return m, st
    raise ValueError(f"unknown mask kind {kind!r}")
