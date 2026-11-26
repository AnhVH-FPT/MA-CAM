"""
cam_head.py - the shared CAM classification head (plan section 4.2).

CamHead: GAP -> Dropout -> Linear(C, 3). With this head the class activation map
    CAM_c(i, j) = sum_k w_ck * A_k(i, j)
is computed in the forward pass from the feature map A and the head weights; it equals Grad-CAM up to
a constant factor and is differentiable, so it can enter the alignment loss without second-order
gradients and costs one matrix product at inference (no backward pass).

CamClassifier wraps any feature extractor: the 1-channel slice in [0, 1] is repeated to 3 channels and
normalised with ImageNet statistics inside the model (so exported ONNX models take the raw slice).
"""
import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CamHead(nn.Module):
    def __init__(self, in_channels: int, n_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_channels, n_classes)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(fmap.mean(dim=(2, 3))))

    def cam(self, fmap: torch.Tensor, cls: torch.Tensor | None = None) -> torch.Tensor:
        """CAM before ReLU / upsampling. cls [B] -> [B,h,w]; cls None -> all classes [B,n_classes,h,w]."""
        w = self.fc.weight.to(fmap.dtype)
        if cls is None:
            return torch.einsum("kc,bchw->bkhw", w, fmap)
        return torch.einsum("bc,bchw->bhw", w[cls], fmap)


class OrigHead(nn.Module):
    """The original torchvision classifier of MobileNetV3-Large (ablation A0): GAP -> Linear(960, 1280,
    ImageNet-pretrained) -> Hardswish -> Dropout -> Linear(1280, 3). It is non-linear in the feature map, so
    there is no exact CAM; cam() returns Grad-CAM at the same (last) feature map, which equals CAM for the
    linear CamHead, so A0 and A1 are scored with the same definition of the explanation."""

    def __init__(self, hidden: nn.Linear, n_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.hidden = hidden
        self.act = nn.Hardswish()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden.out_features, n_classes)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.act(self.hidden(fmap.mean(dim=(2, 3))))))

    def cam(self, fmap: torch.Tensor, cls: torch.Tensor | None = None) -> torch.Tensor:
        """Grad-CAM before ReLU / upsampling (works inside torch.no_grad()); same shapes as CamHead.cam."""
        if cls is None:
            n = self.fc.out_features
            b = fmap.shape[0]
            return torch.stack([self.cam(fmap, torch.full((b,), k, device=fmap.device, dtype=torch.long))
                                for k in range(n)], 1)
        was_training = self.training
        self.eval()
        with torch.enable_grad():
            f = fmap.detach().float().requires_grad_(True)
            with torch.autocast("cuda", enabled=False):
                out = self.forward(f)
                g, = torch.autograd.grad(out.gather(1, cls[:, None]).sum(), f)
        self.train(was_training)
        return torch.einsum("bc,bchw->bhw", g.mean(dim=(2, 3)), f.detach()).to(fmap.dtype)


class CamClassifier(nn.Module):
    def __init__(self, features: nn.Module, channels: int, n_classes: int = 3, dropout: float = 0.2,
                 name: str = "", head: nn.Module | None = None):
        super().__init__()
        self.name = name
        self.features = features
        self.head = head if head is not None else CamHead(channels, n_classes, dropout)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        fmap = self.features(x)
        logits = self.head(fmap)
        return (logits, fmap) if return_features else logits

    def cam(self, fmap, cls=None):
        return self.head.cam(fmap, cls)
