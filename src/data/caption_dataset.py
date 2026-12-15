
"""Datasets and DataLoaders for image captioning."""

import numpy as np
import torch

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from src.data.captions import clean_caption, split_captions
from src.data.cub_dataset import _load_hf, _labels
from src.data.splits import random_split, stratified_split
from src.data.transforms import build_transforms


class CaptionTrainDataset(Dataset):
    """
    Training dataset.

    Each image-caption pair is one sample.
    An image with 10 captions produces 10 training samples.
    """

    def __init__(
    self, hf_split, indices, transform, vocabulary, max_length=60
    ):
        self.split = hf_split
        self.transform = transform
        self.vocabulary = vocabulary
        self.max_length = max_length

        self.samples = []

        for image_idx in indices:
            row = self.split[image_idx]
            captions = split_captions(row["description"] or "")

            for caption in captions:
                self.samples.append((image_idx, caption))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_idx, caption = self.samples[index]

        row = self.split[image_idx]

        image = self.transform(row["image"])
        caption_ids = self.vocabulary.encode(caption)

        if len(caption_ids) > self.max_length:
           caption_ids = (
               caption_ids[:self.max_length - 1]
               + [self.vocabulary.word_to_idx[
                   self.vocabulary.END_TOKEN
                ]]
            )

        return image, torch.tensor(caption_ids, dtype=torch.long)


class CaptionEvalDataset(Dataset):
    """
    Validation/test dataset.

    Each image appears once and keeps all its reference captions.
    """

    def __init__(self, hf_split, indices, transform):
        self.split = hf_split
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image_idx = self.indices[index]
        row = self.split[image_idx]

        image = self.transform(row["image"])
        # Clean references like the training captions, so metrics compare words, not punctuation.
        references = [
            clean_caption(c) for c in split_captions(row["description"] or "")
        ]

        return image, references, image_idx


def caption_train_collate(batch):
    """
    Combine training samples into a batch.

    Captions have different lengths, so shorter captions are padded.
    """
    images, captions = zip(*batch)

    images = torch.stack(images)

    lengths = torch.tensor(
        [len(caption) for caption in captions],
        dtype=torch.long,
    )

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0,
    )

    return images, captions, lengths


def caption_eval_collate(batch):
    """Combine evaluation samples while preserving all reference captions."""
    images, references, image_indices = zip(*batch)

    return (
        torch.stack(images),
        list(references),
        torch.tensor(image_indices, dtype=torch.long),
    )


def _get_train_val_indices(train_hf, cfg):
    """Create reproducible training and validation image indices."""
    data_cfg = cfg.get("data", {})

    labels = _labels(train_hf)
    pool = list(range(len(labels)))

    if data_cfg.get("subset"):
        rng = np.random.RandomState(cfg["seed"])

        pool = sorted(
            rng.choice(
                len(labels),
                data_cfg["subset"],
                replace=False,
            ).tolist()
        )

    val_fraction = data_cfg.get("val_fraction", 0.2)

    if data_cfg.get("subset"):
        train_positions, val_positions = random_split(
            len(pool),
            val_fraction,
            cfg["seed"],
        )
    else:
        train_positions, val_positions = stratified_split(
            [labels[i] for i in pool],
            val_fraction,
            cfg["seed"],
        )

    train_indices = [pool[i] for i in train_positions]
    val_indices = [pool[i] for i in val_positions]

    return train_indices, val_indices


def build_caption_vocabulary(cfg, train_hf=None):
    """
    Build vocabulary using training captions only.

    Validation and test captions are excluded.
    """
    from src.data.vocabulary import Vocabulary

    if train_hf is None:
        train_hf, _, _ = _load_hf()

    train_indices, _ = _get_train_val_indices(train_hf, cfg)

    training_captions = []

    for image_idx in train_indices:
        row = train_hf[image_idx]

        captions = split_captions(
            row["description"] or ""
        )

        training_captions.append(captions)

    vocabulary = Vocabulary(
        min_freq=cfg.get("vocabulary", {}).get("min_freq", 2)
    )

    vocabulary.build(training_captions)

    return vocabulary


def build_caption_datasets(cfg, vocabulary):
    """
    Load CUB-200-2011 and create training, validation and test datasets.
    """

    data_cfg = cfg.get("data", {})
    image_size = data_cfg.get("image_size", 224)

    train_hf, test_hf, _ = _load_hf()

    # Use the same split as vocabulary construction.
    train_indices, val_indices = _get_train_val_indices(
        train_hf,
        cfg,
    )

    train_transform = build_transforms(
        train=True,
        image_size=image_size,
        aug=data_cfg.get("aug"),
    )

    eval_transform = build_transforms(
        train=False,
        image_size=image_size,
    )

    train_dataset = CaptionTrainDataset(
        train_hf,
        train_indices,
        train_transform,
        vocabulary,
        max_length=cfg["transformer"]["max_length"],
    )

    val_dataset = CaptionEvalDataset(
        train_hf,
        val_indices,
        eval_transform,
    )

    test_dataset = CaptionEvalDataset(
        test_hf,
        range(len(test_hf)),
        eval_transform,
    )

    return train_dataset, val_dataset, test_dataset


def build_caption_loaders(cfg, vocabulary):
    """Create DataLoaders for caption training, validation and testing."""

    train_dataset, val_dataset, test_dataset = build_caption_datasets(
        cfg,
        vocabulary,
    )

    data_cfg = cfg.get("data", {})

    common = {
        "batch_size": data_cfg.get("batch_size", 32),
        "num_workers": data_cfg.get("num_workers", 0),
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=caption_train_collate,
        **common,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        collate_fn=caption_eval_collate,
        **common,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        collate_fn=caption_eval_collate,
        **common,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
