
"""Entry point for training the image captioning model."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.caption_dataset import (
    build_caption_loaders,
    build_caption_vocabulary,
)
from src.models.caption_encoder import load_caption_encoder
from src.models.captioner import ImageCaptioner
from src.training.caption_trainer import train_captioner


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(path):
    """Resolve relative paths from the project root."""
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def main():
    parser = argparse.ArgumentParser(
        description="Train the image captioning model."
    )

    parser.add_argument(
        "--config",
        default="configs/captioning.yaml",
        help="Path to the captioning YAML configuration.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Training device, for example cuda or cpu.",
    )

    parser.add_argument(
        "--encoder-checkpoint",
        default=None,
        help="Optional override for the ResNet50 checkpoint path.",
    )

    args = parser.parse_args()

    config_path = resolve_path(args.config)

    with config_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg.get("seed", 42))

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print(f"Using device: {device}")

    # 1. Resolve the pretrained ResNet50 checkpoint.
    checkpoint_value = (
        args.encoder_checkpoint
        or cfg["encoder"]["checkpoint_path"]
    )

    encoder_checkpoint = resolve_path(checkpoint_value)

    if not encoder_checkpoint.exists():
        raise FileNotFoundError(
            "ResNet50 checkpoint was not found: "
            f"{encoder_checkpoint}"
        )

    # 2. Build the vocabulary using training captions only.
    print("\nBuilding vocabulary...")

    vocabulary = build_caption_vocabulary(cfg)

    print(f"Vocabulary size: {len(vocabulary)}")

    vocabulary_path = resolve_path(
        "outputs/checkpoints/caption_vocabulary.json"
    )
    vocabulary.save(str(vocabulary_path))

    print(f"Vocabulary saved to: {vocabulary_path}")

    # 3. Build training, validation and test DataLoaders.
    print("\nBuilding DataLoaders...")

    loaders = build_caption_loaders(cfg, vocabulary)

    print(f"Training samples: {len(loaders['train'].dataset)}")
    print(f"Validation images: {len(loaders['val'].dataset)}")
    print(f"Test images: {len(loaders['test'].dataset)}")

    # 4. Load the trained and frozen ResNet50 encoder.
    print("\nLoading ResNet50 encoder...")

    encoder = load_caption_encoder(
        checkpoint_path=str(encoder_checkpoint),
        device=device,
    )

    print(f"Encoder feature dimension: {encoder.feature_dim}")

    # 5. Create the LSTM captioning model.
    model_cfg = cfg["model"]

    model = ImageCaptioner(
        encoder=encoder,
        vocab_size=len(vocabulary),
        embedding_dim=model_cfg["embedding_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        dropout=model_cfg["dropout"],
    )

    print("\nCaptioning model created successfully.")

    # 6. Train the captioning model.
    training_cfg = cfg["training"]

    checkpoint_path = resolve_path(
        "outputs/checkpoints/best_captioner.pt"
    )

    model, history = train_captioner(
        model=model,
        loaders=loaders,
        vocabulary=vocabulary,
        epochs=training_cfg["epochs"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        patience=training_cfg["patience"],
        checkpoint_path=str(checkpoint_path),
        device=device,
    )

    # 7. Save the training history.
    history_path = resolve_path(
        "outputs/checkpoints/caption_training_history.json"
    )

    history_path.parent.mkdir(parents=True, exist_ok=True)

    history_path.write_text(
        json.dumps(history, indent=4),
        encoding="utf-8",
    )

    print("\nTraining completed successfully.")
    print(f"Best model: {checkpoint_path}")
    print(f"Vocabulary: {vocabulary_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
