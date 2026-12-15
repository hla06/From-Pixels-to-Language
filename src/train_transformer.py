
"""Training entry point for Transformer image captioning."""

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
from src.evaluation.caption_evaluator import evaluate_caption_model
from src.models.spatial_caption_encoder import load_spatial_caption_encoder
from src.models.transformer_captioner import TransformerCaptioner
from src.training.transformer_trainer import train_transformer_captioner
from src.training.tracker import build_tracker


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path):
    """Resolve relative paths from the project root."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the Transformer image captioning model."
    )

    parser.add_argument(
        "--config",
        default="configs/transformer_captioning.yaml",
        help="Path to the Transformer configuration file.",
    )

    parser.add_argument(
        "--encoder-checkpoint",
        default=None,
        help="Path to the trained ResNet50 checkpoint.",
    )

    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"],
        help="Training device. Defaults to CUDA when available.",
    )

    args = parser.parse_args(argv)

    # Load configuration.
    config_path = resolve_path(args.config)

    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    # Initialize experiment tracker.
    tracker = build_tracker(cfg)

    try:
        tracker.log_params({
            "seed": cfg["seed"],
            "encoder": cfg["encoder"],
            "transformer": cfg["transformer"],
            "training": cfg["training"],
            "data": cfg["data"],
        })

        set_seed(cfg["seed"])

        # Select device.
        if args.device is not None:
            device = torch.device(args.device)
        else:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        print(f"Using device: {device}")

        # Resolve the trained ResNet50 checkpoint.
        checkpoint_path = (
            args.encoder_checkpoint
            if args.encoder_checkpoint
            else cfg["encoder"]["checkpoint_path"]
        )

        checkpoint_path = resolve_path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"ResNet50 checkpoint not found: {checkpoint_path}"
            )

        print(f"Loading ResNet50 checkpoint: {checkpoint_path}")

        # Build vocabulary and data loaders.
        print("Building caption vocabulary...")
        vocabulary = build_caption_vocabulary(cfg)

        print(f"Vocabulary size: {len(vocabulary)}")

        tracker.log_params({
            "vocab_size": len(vocabulary),
        })

        print("Building data loaders...")
        loaders = build_caption_loaders(cfg, vocabulary)

        for split in ["train", "val", "test"]:
            print(f"{split} batches: {len(loaders[split])}")

        # Load the frozen spatial ResNet50 encoder.
        print("Loading spatial encoder...")

        spatial_encoder = load_spatial_caption_encoder(
            checkpoint_path=str(checkpoint_path),
            device=device,
        )

        # Build the Transformer captioning model.
        model_cfg = cfg["transformer"]

        model = TransformerCaptioner(
            spatial_encoder=spatial_encoder,
            vocab_size=len(vocabulary),
            feature_dim=cfg["encoder"]["feature_dim"],
            d_model=model_cfg["d_model"],
            nhead=model_cfg["nhead"],
            num_layers=model_cfg["num_layers"],
            dim_feedforward=model_cfg["dim_feedforward"],
            dropout=model_cfg["dropout"],
            max_length=model_cfg["max_length"],
            pad_idx=model_cfg["pad_idx"],
        )

        print("Transformer model created successfully.")

        # Train the Transformer.
        checkpoint_output = resolve_path(
            "outputs/checkpoints/best_transformer_captioner.pt"
        )

        model, history = train_transformer_captioner(
            model=model,
            loaders=loaders,
            vocabulary=vocabulary,
            epochs=cfg["training"]["epochs"],
            learning_rate=cfg["training"]["learning_rate"],
            weight_decay=cfg["training"]["weight_decay"],
            patience=cfg["training"]["patience"],
            checkpoint_path=checkpoint_output,
            device=device,
            tracker=tracker,
        )

        # Save training history.
        history_output = resolve_path(
            "outputs/history/transformer_captioning.json"
        )
        history_output.parent.mkdir(parents=True, exist_ok=True)

        with open(history_output, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=4)

        # Save vocabulary.
        vocabulary_output = resolve_path(
            "outputs/checkpoints/transformer_vocabulary.json"
        )

        vocabulary.save(str(vocabulary_output))

        print(f"Training history saved to: {history_output}")
        print(f"Vocabulary saved to: {vocabulary_output}")

        # Evaluate on the test split.
        print("\nEvaluating Transformer on the test set...")

        metrics, predictions, references = evaluate_caption_model(
            model=model,
            loader=loaders["test"],
            vocabulary=vocabulary,
            device=device,
            max_length=cfg["evaluation"]["max_length"],
        )

        print("\nTest Results:")
        for metric, score in metrics.items():
            print(f"{metric}: {score:.4f}")

        tracker.log_metrics(
            {
                f"test_{name}": score
                for name, score in metrics.items()
            },
            step=len(history["train_loss"]),
        )

        # Save test evaluation.
        evaluation_output = resolve_path(
            "outputs/eval/transformer_captioning.json"
        )
        evaluation_output.parent.mkdir(parents=True, exist_ok=True)

        evaluation_data = {
            "metrics": metrics,
            "predictions": predictions,
            "references": references,
        }

        with open(evaluation_output, "w", encoding="utf-8") as file:
            json.dump(evaluation_data, file, indent=4)

        print(f"\nEvaluation saved to: {evaluation_output}")
        print("Transformer training pipeline completed.")

    finally:
        # Always close the tracker, even if an error occurs.
        tracker.finish()


if __name__ == "__main__":
    main()
