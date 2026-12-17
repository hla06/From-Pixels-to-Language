"""Benchmark for Task 2.1: run open-source pretrained colorizers on OUR test images with OUR metrics.

Fairness rules (so the numbers sit in the same table as our runs):
  * same images: the 5,790 RGB test images, resized to 256 and centre-cropped to 224 exactly as
    in our evaluation (they come from the same test DataLoader);
  * same information: every model only sees the grayscale image our model sees. Zhang et al.'s
    models expect the Lab lightness L, so L is computed from that gray image (R = G = B = gray);
  * same metrics: PSNR, MAE, SSIM and colorfulness from src/evaluation/colorization_metrics.py,
    computed on RGB in [0, 1] at 224x224.

Differences that remain (explain them in the report): the Zhang models were trained on ImageNet
(1.3M images, all classes), not on CUB, and they predict only the ab channels, so their output keeps
the input lightness exactly; our U-Net predicts RGB and must also reproduce the lightness.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.data.colorization_dataset import input_to_gray

# CIE D65 reference white, sRGB primaries
_WHITE = (0.95047, 1.0, 1.08883)
_RGB2XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                         [0.212671, 0.715160, 0.072169],
                         [0.019334, 0.119193, 0.950227]])
_XYZ2RGB = torch.linalg.inv(_RGB2XYZ)
_EPS = 216 / 24389   # (6/29)^3
_KAPPA = 24389 / 27


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp_min(0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _f(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t > _EPS, t.clamp_min(1e-12) ** (1 / 3), (_KAPPA * t + 16) / 116)


def _f_inv(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t ** 3 > _EPS, t ** 3, (116 * t - 16) / _KAPPA)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """[B, 3, H, W] sRGB in [0, 1] -> Lab (L in 0..100, a/b roughly -110..110)."""
    lin = _srgb_to_linear(rgb)
    xyz = torch.einsum("ij,bjhw->bihw", _RGB2XYZ.to(rgb), lin)
    white = torch.tensor(_WHITE, device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
    fx, fy, fz = _f(xyz / white).unbind(1)
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], dim=1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse of rgb_to_lab; output clamped to [0, 1]."""
    L, a, b = lab.unbind(1)
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    white = torch.tensor(_WHITE, device=lab.device, dtype=lab.dtype).view(1, 3, 1, 1)
    xyz = torch.stack([_f_inv(fx), _f_inv(fy), _f_inv(fz)], dim=1) * white
    lin = torch.einsum("ij,bjhw->bihw", _XYZ2RGB.to(lab), xyz)
    return _linear_to_srgb(lin).clamp(0, 1)


def gray_to_lightness(gray: torch.Tensor) -> torch.Tensor:
    """Gray image [B, 1, H, W] in [0, 1] (R = G = B) -> Lab L [B, 1, H, W] in 0..100."""
    y = _srgb_to_linear(gray)  # for a neutral pixel the luminance Y equals the linear value
    return 116 * _f(y) - 16


class ZhangPredictor(nn.Module):
    """Wraps an ECCV16 / SIGGRAPH17 network so it takes our model input and returns RGB in [0, 1].

    Pipeline of the original demo: L resized to 256x256 -> network -> ab, upsampled back to the
    input size -> concatenated with the full-size L -> Lab to RGB.
    """

    def __init__(self, net: nn.Module, size: int = 256):
        super().__init__()
        self.net = net.eval()
        self.size = size

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = gray_to_lightness(input_to_gray(x).float())
        L_small = F.interpolate(L, size=(self.size, self.size), mode="bilinear", align_corners=False)
        ab = self.net(L_small).float()
        ab = F.interpolate(ab, size=L.shape[-2:], mode="bilinear", align_corners=False)
        return lab_to_rgb(torch.cat([L, ab], dim=1))

    def train(self, mode: bool = True):  # always inference: keep BatchNorm statistics fixed
        return super().train(False)


def build_benchmark_model(name: str, pretrained: bool = True) -> ZhangPredictor:
    from src.models.zhang_colorizers import ZHANG_MODELS
    if name not in ZHANG_MODELS:
        raise KeyError(f"Unknown benchmark model '{name}'. Known: {sorted(ZHANG_MODELS)}")
    return ZhangPredictor(ZHANG_MODELS[name](pretrained=pretrained))
