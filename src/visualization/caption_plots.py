"""Captioning figures: loss curves and generated-vs-reference examples."""
import random
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_caption_loss_curves(history: dict, out: Path) -> None:
    """Train and validation loss per epoch, with the best epoch marked."""
    train, val = history["train_loss"], history["val_loss"]
    epochs = list(range(1, len(train) + 1))
    best = min(range(len(val)), key=val.__getitem__)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train, marker="o", label="train loss")
    ax.plot(epochs, val, marker="o", label="validation loss")
    ax.axvline(best + 1, color="gray", linestyle="--", label=f"best epoch ({best + 1})")
    ax.set(xlabel="epoch", ylabel="cross-entropy loss", title="Transformer captioner")
    ax.legend()
    fig.tight_layout()
    _save(fig, out)


def pick_example_indices(n_items: int, n: int, seed: int) -> list[int]:
    """Seeded random choice, so the examples are not hand-picked."""
    return sorted(random.Random(seed).sample(range(n_items), min(n, n_items)))


def plot_caption_examples(images, predictions, references, out: Path, wrap: int = 48) -> None:
    """One row per image: the photo, the generated caption and two reference captions.

    images, predictions and references are aligned lists of equal length.
    """
    rows = len(images)
    fig, axes = plt.subplots(rows, 2, figsize=(10, 2.6 * rows),
                             gridspec_kw={"width_ratios": [1, 2.2]})
    axes = axes.reshape(rows, 2)
    for ax_img, ax_txt, img, pred, refs in zip(axes[:, 0], axes[:, 1], images, predictions, references):
        ax_img.imshow(img)
        ax_img.axis("off")
        ax_txt.axis("off")
        generated = textwrap.fill("Generated: " + pred, wrap)
        shown = "\n".join(textwrap.fill(f"Reference {i + 1}: {r}", wrap) for i, r in enumerate(refs[:2]))
        ax_txt.text(0, 0.95, generated, va="top", fontsize=9, fontweight="bold")
        ax_txt.text(0, 0.50, shown, va="top", fontsize=8.5, color="dimgray")
    fig.tight_layout()
    _save(fig, out)


def _save(fig, out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
