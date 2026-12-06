
"""Training utilities for the image captioning model."""

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def build_caption_optimizer(model, learning_rate=1e-3, weight_decay=1e-4):
    """
    Create an optimizer for trainable captioning parameters.

    Frozen ResNet50 parameters are excluded automatically.
    """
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


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Train the captioning model for one epoch."""

    model.train()

    total_loss = 0.0
    total_batches = 0

    for images, captions, lengths in loader:
        images = images.to(device)
        captions = captions.to(device)

        optimizer.zero_grad()

        # Predict the next word using the image and previous words.
        logits = model(images, captions)

        # The target is the caption shifted one position to the left.
        targets = captions[:, 1:]

        # Ignore padding tokens when calculating the loss.
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        loss.backward()

        # Prevent excessively large gradients.
        torch.nn.utils.clip_grad_norm_(
            [
                parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            ],
            max_norm=5.0,
        )

        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def evaluate_caption_loss(model, loader, criterion, vocabulary, device):
    """
    Calculate validation loss using the first reference caption
    for each image.

    All reference captions remain available for BLEU/ROUGE evaluation.
    """
    model.eval()

    total_loss = 0.0
    total_batches = 0

    for images, references, image_indices in loader:
        images = images.to(device)

        # Encode one reference caption per image.
        encoded_captions = []

        for image_references in references:
            if image_references:
                caption = image_references[0]
            else:
                caption = ""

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

        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


def train_captioner(
    model,
    loaders,
    vocabulary,
    epochs=20,
    learning_rate=1e-3,
    weight_decay=1e-4,
    patience=5,
    checkpoint_path="outputs/checkpoints/best_captioner.pt",
    device=None,
):
    """
    Complete training process with validation loss and early stopping.

    Saves the model whenever validation loss improves.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device)

    model = model.to(device)

    optimizer = build_caption_optimizer(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
        )

        val_loss = evaluate_caption_loss(
            model,
            loaders["val"],
            criterion,
            vocabulary,
            device,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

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

            print("Best captioning checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    # Restore the best model weights.
    best_checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(best_checkpoint["model_state"])

    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best checkpoint: {checkpoint_path}")

    return model, history
