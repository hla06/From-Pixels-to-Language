
"""Training utilities for the Transformer image captioning model."""

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from src.training.tracker import NullTracker


def build_transformer_optimizer(
    model,
    learning_rate=1e-4,
    weight_decay=1e-4,
):
    """Create an optimizer for trainable Transformer parameters."""

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("The model has no trainable parameters.")

    return torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )


def train_transformer_one_epoch(
    model, loader, optimizer, criterion, device
):
    """Train the Transformer for one epoch."""

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for images, captions, lengths in loader:
        images = images.to(device)
        captions = captions.to(device)

        optimizer.zero_grad()

        logits = model(images, captions)
        targets = captions[:, 1:]

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [
                p for p in model.parameters()
                if p.requires_grad
            ],
            max_norm=5.0,
        )

        optimizer.step()

        valid_tokens = targets.ne(0).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate_transformer_loss(
    model, loader, criterion, vocabulary, device
):
    """Evaluate validation loss using the first reference caption."""

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for images, references, image_indices in loader:
        images = images.to(device)

        encoded_captions = []

        for image_references in references:
            caption = image_references[0] if image_references else ""

            encoded_captions.append(
                torch.tensor(
                    vocabulary.encode(caption),
                    dtype=torch.long,
                )
            )

        captions = pad_sequence(
            encoded_captions,
            batch_first=True,
            padding_value=0,
        ).to(device)

        logits = model(images, captions)
        targets = captions[:, 1:]

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        valid_tokens = targets.ne(0).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)


def train_transformer_captioner(
    model,
    loaders,
    vocabulary,
    epochs=20,
    learning_rate=1e-4,
    weight_decay=1e-4,
    patience=5,
    checkpoint_path="outputs/checkpoints/best_transformer_captioner.pt",
    device=None,
    tracker=None,
):
    """Train the Transformer with validation and early stopping."""
    if tracker is None:
        tracker = NullTracker()

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    model = model.to(device)

    optimizer = build_transformer_optimizer(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(epochs):

        train_loss = train_transformer_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
        )

        val_loss = evaluate_transformer_loss(
            model,
            loaders["val"],
            criterion,
            vocabulary,
            device,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        tracker.log_metrics(
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
            },
            step=epoch + 1,
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "vocab_size": len(vocabulary),
                    "vocabulary": vocabulary.word_to_idx,
                },
                checkpoint_path,
            )

            print("Best Transformer checkpoint saved.")
            tracker.log_artifact(
                str(checkpoint_path),
                "best_transformer_captioner",
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    best_checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(best_checkpoint["model_state"])

    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best checkpoint: {checkpoint_path}")

    return model, history
