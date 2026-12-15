
"""Evaluate a saved Transformer captioning checkpoint without training."""

import json
from pathlib import Path

import torch
import yaml

from src.data.caption_dataset import build_caption_loaders
from src.data.vocabulary import Vocabulary
from src.evaluation.caption_evaluator import evaluate_caption_model
from src.models.spatial_caption_encoder import load_spatial_caption_encoder
from src.models.transformer_captioner import TransformerCaptioner


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "transformer_captioning.yaml"
CHECKPOINT_PATH = ROOT / "outputs" / "checkpoints" / "best_transformer_captioner.pt"
OUTPUT_PATH = ROOT / "outputs" / "eval" / "transformer_captioning.json"


def main():
    # Load configuration.
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load the existing best checkpoint.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    # Reconstruct the exact vocabulary saved during training.
    vocabulary = Vocabulary(
        min_freq=cfg.get("vocabulary", {}).get("min_freq", 2)
    )
    vocabulary.word_to_idx = checkpoint["vocabulary"]
    vocabulary.idx_to_word = {
        int(index): word
        for word, index in vocabulary.word_to_idx.items()
    }

    if len(vocabulary) != checkpoint["vocab_size"]:
        raise ValueError("Checkpoint vocabulary size does not match.")

    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Best checkpoint epoch: {checkpoint['epoch']}")

    # Build the original test loader.
    loaders = build_caption_loaders(cfg, vocabulary)
    test_loader = loaders["test"]

    print(f"Test images: {len(test_loader.dataset)}")

    # Load the frozen ResNet50 spatial encoder.
    encoder_path = ROOT / cfg["encoder"]["checkpoint_path"]
    spatial_encoder = load_spatial_caption_encoder(
        checkpoint_path=str(encoder_path),
        device=device,
    )

    # Recreate the Transformer using the training configuration.
    transformer_cfg = cfg["transformer"]

    model = TransformerCaptioner(
        spatial_encoder=spatial_encoder,
        vocab_size=len(vocabulary),
        feature_dim=cfg["encoder"]["feature_dim"],
        d_model=transformer_cfg["d_model"],
        nhead=transformer_cfg["nhead"],
        num_layers=transformer_cfg["num_layers"],
        dim_feedforward=transformer_cfg["dim_feedforward"],
        dropout=transformer_cfg["dropout"],
        max_length=transformer_cfg["max_length"],
        pad_idx=transformer_cfg["pad_idx"],
    ).to(device)

    # Load trained Transformer weights. No optimizer or training is used.
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Generating captions and calculating evaluation metrics...")

    metrics, predictions, references = evaluate_caption_model(
        model=model,
        loader=test_loader,
        vocabulary=vocabulary,
        device=device,
        max_length=cfg["evaluation"]["max_length"],
    )

    # Save metrics and all generated/reference captions.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)),
        "best_epoch": checkpoint["epoch"],
        "test_image_count": len(predictions),
        "metrics": metrics,
        "predictions": predictions,
        "references": references,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\nEvaluation results")
    print("-" * 40)

    for metric_name, score in metrics.items():
        print(f"{metric_name}: {score:.4f}")

    print(f"\nSaved results to: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
