"""Grayscale -> colour pairs for Task 2.1, built on the fly from the CUB images.

Each item is (input, target):
  input  : the grayscale image repeated to 3 channels and ImageNet-normalised (encoder input)
  target : the original colour image as a [0, 1] tensor

Augmentation is geometric only (crop, flip) and is applied to the COLOUR image before the gray
version is derived, so input and target always show the same pixels. Colour jitter (used for
classification) is deliberately absent: it would change the ground-truth colours.
The train/val split is exactly Task 1's (same seed, same stratified split), so the encoder never
saw the validation or test images of this task. Images stored as non-RGB files have no colour
target and are dropped.
"""
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.cub_dataset import _labels, _load_hf
from src.data.splits import random_split, stratified_split
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.training.seed import seed_worker

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def build_pair_transform(train: bool, image_size: int = 224):
    """PIL image -> (gray input [3,H,W] normalised, colour target [3,H,W] in [0,1])."""
    resize = round(image_size * 256 / 224)  # same sizes as the classification transforms
    if train:
        geometry = T.Compose([T.Resize(resize), T.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
                              T.RandomHorizontalFlip(0.5)])  # no vertical flip: birds are upright
    else:
        geometry = T.Compose([T.Resize(resize), T.CenterCrop(image_size)])

    def apply(im):
        im = geometry(im.convert("RGB"))
        target = TF.to_tensor(im)                    # colour, [0, 1]
        gray = TF.to_tensor(im.convert("L"))         # luminance, [1, H, W]
        return (gray.repeat(3, 1, 1) - _MEAN) / _STD, target

    return apply


def input_to_gray(inp: torch.Tensor) -> torch.Tensor:
    """Undo the normalisation of a model input ([..., 3, H, W]) -> gray image [..., 1, H, W] in [0, 1]."""
    return (inp[..., :1, :, :] * IMAGENET_STD[0] + IMAGENET_MEAN[0]).clamp(0, 1)


class ColorizationDataset(Dataset):
    """View of an HF split restricted to `indices`; yields (gray input, colour target)."""

    def __init__(self, hf_split, indices: Sequence[int], transform):
        self.split = hf_split
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.transform(self.split[self.indices[i]]["image"])


def non_rgb_indices(hf_split, name: str, only=None, cache_dir: str = "outputs/data") -> set:
    """Indices of images whose file is not RGB (gray, palette, RGBA...). A full scan decodes every
    image once, so its result is cached; with `only` (smoke runs) just those indices are checked."""
    path = Path(cache_dir) / f"non_rgb_{name}.json"
    if only is None and path.exists():
        return set(json.loads(path.read_text(encoding="utf-8")))
    indices = range(len(hf_split)) if only is None else only
    bad = {int(i) for i in indices if hf_split[int(i)]["image"].mode != "RGB"}
    if only is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sorted(bad)), encoding="utf-8")
    return bad


def load_colorization_data(cfg: dict):
    """Return (train_ds, val_ds, test_ds). Same splits as Task 1 minus non-RGB images."""
    d = cfg.get("data", {})
    size = d.get("image_size", 224)
    frac = d.get("val_fraction", 0.2)
    train_hf, test_hf, _ = _load_hf()
    labels = _labels(train_hf)
    pool = list(range(len(labels)))
    smoke = bool(d.get("subset"))
    if smoke:  # CPU pipeline check: seeded random subset, as in load_cub
        rng = np.random.RandomState(cfg["seed"])
        pool = sorted(rng.choice(len(labels), d["subset"], replace=False).tolist())
        tr, va = random_split(len(pool), frac, cfg["seed"])
    else:
        tr, va = stratified_split([labels[i] for i in pool], frac, cfg["seed"])
    tr_idx, va_idx = [pool[i] for i in tr], [pool[i] for i in va]
    test_idx = list(range(len(test_hf)))
    if smoke:
        test_idx = test_idx[: d["subset"]]
    bad_train = non_rgb_indices(train_hf, "train", only=pool if smoke else None)
    bad_test = non_rgb_indices(test_hf, "test", only=test_idx if smoke else None)
    tr_idx = [i for i in tr_idx if i not in bad_train]
    va_idx = [i for i in va_idx if i not in bad_train]
    test_idx = [i for i in test_idx if i not in bad_test]
    return (ColorizationDataset(train_hf, tr_idx, build_pair_transform(True, size)),
            ColorizationDataset(train_hf, va_idx, build_pair_transform(False, size)),
            ColorizationDataset(test_hf, test_idx, build_pair_transform(False, size)))


def build_colorization_loaders(cfg: dict) -> dict:
    train_ds, val_ds, test_ds = load_colorization_data(cfg)
    d = cfg.get("data", {})
    gen = torch.Generator().manual_seed(cfg["seed"])  # fixes shuffle order
    kw = dict(batch_size=d.get("batch_size", cfg["train"]["batch_size"]),
              num_workers=d.get("num_workers", 0), worker_init_fn=seed_worker, generator=gen)
    return {
        "train": DataLoader(train_ds, shuffle=True, drop_last=True, **kw),
        "val": DataLoader(val_ds, shuffle=False, **kw),
        "test": DataLoader(test_ds, shuffle=False, **kw),
    }
