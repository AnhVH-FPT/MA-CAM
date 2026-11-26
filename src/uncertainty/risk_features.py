"""
risk_features.py - mask-free explanation features for explanation-aware selective prediction (plan 4.4, RQ3).

All features use the PREDICTED class y_hat and the image only (the head mask is derived from the image by
src/datasets/preprocess_h2.py; tumorMask is never used):
  cam_entropy        spatial entropy of the normalised ReLU CAM (8 x 8 main head), divided by log(64)
  cam16_entropy      same for the 16 x 16 map: H2 auxiliary CAM head; models without it use Grad-CAM at the
                     stride-16 stage (src/xai/methods/attributions.py)
  scale_consistency  Pearson correlation between the 8 x 8 CAM (bilinearly resized to 16 x 16) and the 16 x 16 map
  outside_head       share of the (256 x 256 upsampled) CAM energy outside the head mask
  stability          Pearson correlation between the 8 x 8 CAM of x and of x + N(0, 0.01^2) (fixed noise seed)
"""
import torch
import torch.nn.functional as F

from src.xai.methods.attributions import _tap_grads, core


def _entropy(m: torch.Tensor) -> torch.Tensor:
    p = m.flatten(1)
    p = p / p.sum(1, keepdim=True).clamp_min(1e-12)
    return -(p * (p.clamp_min(1e-12)).log()).sum(1) / torch.log(torch.tensor(float(p.shape[1])))


def _pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.flatten(1), b.flatten(1)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


@torch.no_grad()
def _cam8(model, x, yh):
    c = core(model)
    _, f8 = c(x, return_features=True)
    return F.relu(c.cam(f8.float(), yh).float())


def explanation_features(model, x: torch.Tensor, head: torch.Tensor, yh: torch.Tensor, noise_seed: int = 0) -> dict:
    """x [B,1,H,W], head bool [B,1,H,W], yh predicted class [B] -> dict of [B] tensors."""
    c8 = _cam8(model, x, yh)
    if hasattr(model, "aux"):                                   # H2: auxiliary CAM head at stride 16
        with torch.no_grad():
            _, _, f8, f16 = model(x, return_maps=True)
            c16 = F.relu(torch.einsum("bc,bchw->bhw", model.aux.weight.float()[yh], f16.float()))
    else:
        a, g = _tap_grads(model, x, yh)
        c16 = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))
    c8_16 = F.interpolate(c8.unsqueeze(1), size=c16.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    up = F.interpolate(c8.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False)
    out_head = (up * (~head).float()).flatten(1).sum(1) / up.flatten(1).sum(1).clamp_min(1e-12)
    gen = torch.Generator(device=x.device).manual_seed(noise_seed)
    xn = (x + 0.01 * torch.randn(x.shape, generator=gen, device=x.device)).clamp(0, 1)
    c8n = _cam8(model, xn, yh)
    return {"cam_entropy": _entropy(c8), "cam16_entropy": _entropy(c16),
            "scale_consistency": _pearson(c8_16, c16), "outside_head": out_head,
            "stability": _pearson(c8, c8n)}


FEATURES = ["cam_entropy", "cam16_entropy", "scale_consistency", "outside_head", "stability"]
