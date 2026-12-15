
"""Evaluation utilities for image captioning."""

import torch

from src.evaluation.caption_metrics import evaluate_captions


@torch.no_grad()
def generate_captions(
    model,
    loader,
    vocabulary,
    device,
    max_length=60,
):
    """
    Generate one caption for every image in a DataLoader.

    Returns:
        predictions: generated captions.
        references: all human-written reference captions.
    """
    model.eval()

    predictions = []
    references = []

    for images, batch_references, image_indices in loader:
        images = images.to(device)

        generated_tokens = model.generate(
            images,
            start_token_id=vocabulary.word_to_idx[
                vocabulary.START_TOKEN
            ],
            end_token_id=vocabulary.word_to_idx[
                vocabulary.END_TOKEN
            ],
            max_length=max_length,
        )

        for token_ids in generated_tokens.cpu().tolist():
            predictions.append(
                vocabulary.decode(token_ids)
            )

        references.extend(batch_references)

    return predictions, references


def evaluate_caption_model(
    model,
    loader,
    vocabulary,
    device=None,
    max_length=60,
):
    """
    Generate captions and calculate BLEU and ROUGE-L.

    Returns:
        metrics: BLEU and ROUGE-L scores.
        predictions: generated captions.
        references: human-written reference captions.
    """
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    model = model.to(device)

    predictions, references = generate_captions(
        model=model,
        loader=loader,
        vocabulary=vocabulary,
        device=device,
        max_length=max_length,
    )

    metrics = evaluate_captions(
        predictions,
        references,
    )

    return metrics, predictions, references
