"""Colorization metrics. Every function takes [B, 3, H, W] tensors in [0, 1] and returns one value per image.

- PSNR (dB): 10*log10(1/MSE). Higher is better; +3 dB means half the squared error. Penalises large
  colour errors heavily, so it favours safe, desaturated guesses.
- MAE: mean absolute pixel error in [0, 1] (multiply by 255 for 8-bit levels). Lower is better.
- SSIM: structural similarity of local patches (luminance, contrast, structure), 1 = identical.
  Colorization keeps the luminance, so SSIM is high even for wrong colours; read it with PSNR/MAE.
- Colorfulness (Hasler & Suesstrunk): how colourful an image is. Not an error: compare the model's
  value with the ground truth's. A much lower value means washed-out predictions.
"""
import torch
import torch.nn.functional as F

from src.data.colorization_dataset import input_to_gray


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3)).clamp_min(eps)
    return 10 * torch.log10(1.0 / mse)


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean(dim=(1, 2, 3))


def _gaussian_window(channels: int, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor, size: int = 11, sigma: float = 1.5,
         data_range: float = 1.0) -> torch.Tensor:
    """Mean SSIM over a Gaussian 11x11 window, averaged over channels and pixels (per image)."""
    c = pred.shape[1]
    w = _gaussian_window(c, size, sigma).to(device=pred.device, dtype=pred.dtype)
    pad = size // 2

    def blur(t):
        return F.conv2d(t, w, padding=pad, groups=c)

    mu_x, mu_y = blur(pred), blur(target)
    var_x = blur(pred * pred) - mu_x ** 2
    var_y = blur(target * target) - mu_y ** 2
    cov = blur(pred * target) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return s.mean(dim=(1, 2, 3))


def colorfulness(img: torch.Tensor) -> torch.Tensor:
    x = img * 255
    rg = (x[:, 0] - x[:, 1]).flatten(1)
    yb = (0.5 * (x[:, 0] + x[:, 1]) - x[:, 2]).flatten(1)
    std = torch.sqrt(rg.std(dim=1) ** 2 + yb.std(dim=1) ** 2)
    mean = torch.sqrt(rg.mean(dim=1) ** 2 + yb.mean(dim=1) ** 2)
    return std + 0.3 * mean


def batch_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """Per-image tensors for every metric."""
    return {"psnr": psnr(pred, target), "mae": mae(pred, target), "ssim": ssim(pred, target),
            "colorfulness": colorfulness(pred), "colorfulness_target": colorfulness(target)}


def gray_baseline(x: torch.Tensor) -> torch.Tensor:
    """Trivial baseline: 'colourize' by returning the grayscale image unchanged."""
    return input_to_gray(x).expand(-1, 3, -1, -1)


@torch.no_grad()
def evaluate_predictors(predictors: dict, loader, device: str) -> dict:
    """One pass over `loader` for several predictors {name: fn(x) -> [B,3,H,W] in [0,1]}.

    Returns {name: {"metrics": {metric: mean, ..., "mae_255", "n_images"}, "psnr": per-image PSNR array}}.
    """
    sums = {n: {} for n in predictors}
    per_image_psnr = {n: [] for n in predictors}
    count = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        count += len(y)
        for name, fn in predictors.items():
            m = batch_metrics(fn(x).float().clamp(0, 1), y)
            per_image_psnr[name].append(m["psnr"].cpu())
            for k, v in m.items():
                sums[name][k] = sums[name].get(k, 0.0) + v.sum().item()
    out = {}
    for name in predictors:
        metrics = {k: v / count for k, v in sums[name].items()}
        metrics["mae_255"] = metrics["mae"] * 255
        metrics["n_images"] = count
        out[name] = {"metrics": metrics, "psnr": torch.cat(per_image_psnr[name]).numpy()}
    return out
