"""
attributions.py - explanation maps used in Phase 2B (plan section 6.2, RQ2).

Every function takes a classifier `model` (CamClassifier, or H2Model whose .base is a CamClassifier),
a batch x [B,1,H,W] in [0,1] and target classes y [B], and returns non-negative maps [B,H,W] (float32)
on the input grid. All maps explain the TARGET class (the true class in the evaluation).

  cam        main-head CAM (8 x 8, what H2 aligns), ReLU, bilinear upsampling       [same as localization.py]
  gradcam    Grad-CAM [REF-38] at the stride-16 stage (features[TAPS]); NOT the last layer, because with a
             GAP + linear head Grad-CAM at the last layer equals the CAM up to a constant (plan section 4.2)
  gradcampp  Grad-CAM++ [REF-40] at the same stride-16 stage
  ig         Integrated Gradients [REF-37], black-image baseline (= background after per-slice
             normalisation), `steps` Riemann-trapezoid points, |attribution|, smoothed by a 5 x 5 box filter
             (pixel-level, independent of any feature map); bfloat16 autocast, 4 alphas per chunk (8 GB GPU)
"""
import torch
import torch.nn.functional as F

from src.models.h2.h2_model import TAPS


def core(model):
    return model.base if hasattr(model, "base") else model


def _up(m: torch.Tensor, hw) -> torch.Tensor:
    return F.interpolate(m.unsqueeze(1).float(), size=hw, mode="bilinear", align_corners=False).squeeze(1)


def cam(model, x, y):
    c = core(model)
    with torch.no_grad():
        _, f8 = c(x, return_features=True)
        m = F.relu(c.cam(f8.float(), y).float())
    return _up(m, x.shape[-2:])


def _tap_grads(model, x, y):
    """Activation A and d(logit_y)/dA at the stride-16 stage."""
    c = core(model)
    layer = c.features[TAPS[c.name][0]]
    store = {}

    def hook(_, __, out):
        store["a"] = out

    h = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = c(x.clone().requires_grad_(True))     # parameters may be frozen
            score = logits.gather(1, y[:, None]).sum()
            (g,) = torch.autograd.grad(score, store["a"])
    finally:
        h.remove()
    return store["a"].detach().float(), g.detach().float()


def gradcam(model, x, y):
    a, g = _tap_grads(model, x, y)
    w = g.mean(dim=(2, 3), keepdim=True)
    return _up(F.relu((w * a).sum(1)), x.shape[-2:])


def gradcampp(model, x, y):
    a, g = _tap_grads(model, x, y)
    g2, g3 = g.pow(2), g.pow(3)
    sa = a.sum(dim=(2, 3), keepdim=True)
    alpha = g2 / (2 * g2 + sa * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    w = (alpha * F.relu(g)).sum(dim=(2, 3), keepdim=True)
    return _up(F.relu((w * a).sum(1)), x.shape[-2:])


def integrated_gradients(model, x, y, steps: int = 32, chunk: int = 4):
    c = core(model)
    alphas = torch.linspace(0, 1, steps, device=x.device)
    wts = torch.ones(steps, device=x.device)
    wts[0] = wts[-1] = 0.5                                   # trapezoid rule
    total = torch.zeros_like(x)
    for s in range(0, steps, chunk):
        a = alphas[s:s + chunk]
        xs = (a.view(-1, 1, 1, 1, 1) * x.unsqueeze(0)).reshape(-1, *x.shape[1:]).requires_grad_(True)
        ys = y.repeat(len(a))
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            score = c(xs).float().gather(1, ys[:, None]).sum()
            (g,) = torch.autograd.grad(score, xs)
        total += (g.view(len(a), *x.shape) * wts[s:s + chunk].view(-1, 1, 1, 1, 1)).sum(0)
    attr = (x * total / (steps - 1)).abs()
    return F.avg_pool2d(attr, 5, stride=1, padding=2).squeeze(1)


METHODS = {"cam": cam, "gradcam": gradcam, "gradcampp": gradcampp, "ig": integrated_gradients}
