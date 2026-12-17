"""Figures for Task 2.1: grayscale | prediction | ground truth grids, training curves, run comparison."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _save(fig, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_colorization_grid(items: list, title: str, path: str) -> None:
    """One column per example; rows: grayscale input, prediction, ground truth.

    Each item: {"gray": [H,W] array in [0,1], "pred": [H,W,3], "target": [H,W,3], "psnr": float}.
    """
    n = max(len(items), 1)
    fig, axes = plt.subplots(3, n, figsize=(2.4 * n, 7.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for j, it in enumerate(items):
        axes[0, j].imshow(it["gray"], cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(it["pred"].clip(0, 1))
        axes[2, j].imshow(it["target"].clip(0, 1))
        axes[1, j].set_title(f"PSNR {it['psnr']:.1f} dB", fontsize=8)
    for row, label in enumerate(("grayscale input", "prediction", "ground truth")):
        axes[row, 0].text(-0.08, 0.5, label, transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="right", fontsize=9)
    fig.suptitle(title)
    _save(fig, path)


def plot_color_curves(histories: dict, path) -> None:
    """histories: {run_name: [epoch dicts]}. Training vs validation loss, and validation PSNR / SSIM."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, hist in histories.items():
        ep = [h["epoch"] for h in hist]
        line, = axes[0].plot(ep, [h["train_loss"] for h in hist], linestyle="--", alpha=0.7)
        axes[0].plot(ep, [h["val_loss"] for h in hist], color=line.get_color(), label=name)
        axes[1].plot(ep, [h["val_psnr"] for h in hist], label=name)
        axes[2].plot(ep, [h["val_ssim"] for h in hist], label=name)
    axes[0].set_title("loss (dashed = train, solid = validation)")
    axes[1].set_title("validation PSNR (dB)")
    axes[2].set_title("validation SSIM")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    _save(fig, path)


def plot_color_comparison(results: dict, path) -> None:
    """results: {run_name: metrics dict}. Bars for PSNR, MAE (8-bit levels), SSIM, colorfulness."""
    keys = [("psnr", "PSNR (dB, higher better)"), ("mae_255", "MAE (0-255, lower better)"),
            ("ssim", "SSIM (higher better)"), ("colorfulness", "colorfulness (closer to target)")]
    names = list(results)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.2))
    for ax, (key, label) in zip(axes, keys):
        ax.bar(range(len(names)), [results[n][key] for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    target_cf = next(iter(results.values())).get("colorfulness_target")
    if target_cf is not None:
        axes[-1].axhline(target_cf, color="red", linestyle="--", label="ground truth")
        axes[-1].legend(fontsize=7)
    _save(fig, path)


def save_method_comparison_grid(rows: dict, path: str, title: str = "") -> None:
    """Same test images under several methods. rows: {label: list of [H,W] or [H,W,3] arrays}.

    One row per method (e.g. grayscale input, ours, ECCV16, SIGGRAPH17, ground truth), one column
    per image, so differences between methods are read down a column.
    """
    labels = list(rows)
    n = max(len(v) for v in rows.values())
    fig, axes = plt.subplots(len(labels), n, figsize=(2.4 * n, 2.5 * len(labels)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, label in enumerate(labels):
        for c, img in enumerate(rows[label]):
            if img.ndim == 2:
                axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=1)
            else:
                axes[r, c].imshow(img.clip(0, 1))
        axes[r, 0].text(-0.08, 0.5, label, transform=axes[r, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=9)
    if title:
        fig.suptitle(title)
    _save(fig, path)
