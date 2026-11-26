"""
align_loss.py - training objectives of H2 and of the RRR control (plan section 4.3).

H2 alignment (feature level)
    L = L_CE + lambda_t * L_align,   L_align = 1 - sum(ReLU(CAM_y) * M~) / sum(ReLU(CAM_y))
  * CAM_y is the class activation map of the true class y. It is taken at two depths and the two losses
    are averaged: the 8x8 map of the main CAM head and the 16x16 map of an auxiliary CAM head at the
    stride-16 stage (src/models/h2/h2_model.py).
  * M~ is the tumour mask dilated by a disk of radius r pixels (on the 256 x 256 model input, after
    augmentation) and area-averaged down to the CAM grid, so a grid cell gets the fraction of its area that
    lies inside the dilated tumour.
  * lambda_t grows linearly from 0 to lambda over the first `warmup_epochs` epochs (per optimiser step).

RRR control ("Right for the Right Reasons", Ross et al. 2017; pixel level)
    L = L_CE + lambda_t * sum_pixels ((1 - M~) * d/dx sum_k log p_k(x))^2      (mean over the batch)
  i.e. the input gradient of the summed log-probabilities is penalised outside the dilated mask. It needs
  a double backward pass (create_graph=True). PyTorch has no second derivative for hardsigmoid, so for
  RRR the Hardsigmoid / Hardswish modules of MobileNetV3 are swapped for the same functions written with
  clamp (twice differentiable, mathematically identical), and grouped (depthwise) convolutions are
  wrapped in GroupedConvFn, whose input gradient is a conv_transpose2d: PyTorch's own double backward of
  a grouped convolution loops over the groups (~25x slower on MobileNetV3). See double_differentiable().

tumorMask is used only here (training loss, training patients) and in evaluation, never at inference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_DISKS: dict = {}


def _disk(r: int, device) -> torch.Tensor:
    key = (r, str(device))
    if key not in _DISKS:
        yy, xx = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
        _DISKS[key] = ((yy ** 2 + xx ** 2) <= r * r).float().view(1, 1, 2 * r + 1, 2 * r + 1).to(device)
    return _DISKS[key]


@torch.no_grad()
def dilate(mask: torch.Tensor, r: int) -> torch.Tensor:
    """bool/float mask [B,1,H,W] -> float {0,1} mask dilated by a disk of radius r pixels (r = 0: unchanged)."""
    m = mask.float()
    if r <= 0:
        return m
    return (F.conv2d(m, _disk(r, m.device), padding=r) > 0.5).float()


@torch.no_grad()
def to_grid(mask: torch.Tensor, hw) -> torch.Tensor:
    """float mask [B,1,H,W] -> [B,h,w] fraction of every grid cell covered by the mask."""
    return F.adaptive_avg_pool2d(mask, hw).squeeze(1)


def align_term(cam: torch.Tensor, mask_grid: torch.Tensor, eps: float = 1e-6,
               weight: torch.Tensor | None = None) -> torch.Tensor:
    """cam [B,h,w] (true class, before ReLU), mask_grid [B,h,w] in [0,1] -> scalar mean L_align.
    weight [B] bool/float (mask-budget experiment E2): mean over the slices whose mask is available only."""
    e = F.relu(cam.float())
    inside = (e * mask_grid).sum(dim=(1, 2))
    per = 1.0 - inside / (e.sum(dim=(1, 2)) + eps)
    if weight is None:
        return per.mean()
    w = weight.float()
    return (per * w).sum() / w.sum().clamp_min(1.0)


def h2_align_loss(cam8: torch.Tensor, cam16: torch.Tensor, mask_dil: torch.Tensor,
                  levels: str = "8+16", weight: torch.Tensor | None = None) -> torch.Tensor:
    """Average of the alignment losses of the two CAM depths; mask_dil float [B,1,H,W].
    levels "8" (Phase-3 ablation) aligns the main 8 x 8 CAM only. weight: see align_term."""
    if levels == "8":
        return align_term(cam8, to_grid(mask_dil, cam8.shape[-2:]), weight=weight)
    if levels != "8+16":
        raise ValueError(f"unknown CAM levels {levels!r}")
    return 0.5 * (align_term(cam8, to_grid(mask_dil, cam8.shape[-2:]), weight=weight)
                  + align_term(cam16, to_grid(mask_dil, cam16.shape[-2:]), weight=weight))


def rrr_penalty(logits: torch.Tensor, x: torch.Tensor, mask_dil: torch.Tensor) -> torch.Tensor:
    """x must require grad and logits must depend on it; mask_dil float [B,1,H,W] (1 = allowed region)."""
    logp = F.log_softmax(logits.float(), dim=1)
    (g,) = torch.autograd.grad(logp.sum(), x, create_graph=True)
    return ((1.0 - mask_dil) * g.float()).pow(2).sum(dim=(1, 2, 3)).mean()


def ramp(lam: float, step: int, warmup_steps: int) -> float:
    """Linear warm-up of the loss weight from 0 to lam over warmup_steps optimiser steps."""
    if warmup_steps <= 0:
        return lam
    return lam * min(1.0, step / warmup_steps)


class ClampHardsigmoid(nn.Module):
    def forward(self, x):
        return torch.clamp(x + 3.0, 0.0, 6.0) / 6.0


class ClampHardswish(nn.Module):
    def forward(self, x):
        return x * torch.clamp(x + 3.0, 0.0, 6.0) / 6.0


class GroupedConvFn(torch.autograd.Function):
    """conv2d (no bias) whose backward is built from differentiable first-order ops, so that a second
    backward pass never reaches aten::_convolution_double_backward."""

    @staticmethod
    def forward(ctx, x, w, stride, padding, dilation, groups):
        ctx.save_for_backward(x, w)
        ctx.conf = (stride, padding, dilation, groups)
        return F.conv2d(x, w, None, stride, padding, dilation, groups)

    @staticmethod
    def backward(ctx, go):
        x, w = ctx.saved_tensors
        s, p, d, g = ctx.conf
        gx = gw = None
        if ctx.needs_input_grad[0]:
            k = w.shape[-2:]
            op = [x.shape[2 + i] - ((go.shape[2 + i] - 1) * s[i] - 2 * p[i] + d[i] * (k[i] - 1) + 1) for i in (0, 1)]
            gx = F.conv_transpose2d(go, w.to(go.dtype), None, s, p, tuple(op), g, d)
        if ctx.needs_input_grad[1]:
            gw = torch.ops.aten.convolution_backward(go, x, w, None, list(s), list(p), list(d), False, [0, 0], g,
                                                     [False, True, False])[1]
        return gx, gw, None, None, None, None


class DoubleBackwardConv2d(nn.Conv2d):
    def forward(self, x):
        if torch.is_autocast_enabled():                  # mimic autocast for conv2d inside the custom Function
            x = x.to(torch.get_autocast_dtype("cuda"))
        w = self.weight.to(x.dtype)
        with torch.autocast("cuda", enabled=False):
            out = GroupedConvFn.apply(x, w, self.stride, self.padding, self.dilation, self.groups)
        return out if self.bias is None else out + self.bias.to(out.dtype).view(1, -1, 1, 1)


def double_differentiable(model: nn.Module) -> nn.Module:
    """For RRR: replace nn.Hardsigmoid / nn.Hardswish (no double backward in PyTorch) by clamp formulations
    and grouped convolutions by DoubleBackwardConv2d (same parameters, same state_dict keys)."""
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Hardsigmoid):
                setattr(mod, cname, ClampHardsigmoid())
            elif isinstance(child, nn.Hardswish):
                setattr(mod, cname, ClampHardswish())
            elif type(child) is nn.Conv2d and child.groups > 1 and child.padding_mode == "zeros":
                new = DoubleBackwardConv2d(child.in_channels, child.out_channels, child.kernel_size, child.stride,
                                           child.padding, child.dilation, child.groups, child.bias is not None,
                                           device=child.weight.device, dtype=child.weight.dtype)
                new.load_state_dict(child.state_dict())
                setattr(mod, cname, new)
    return model
