
"""Frozen ResNet50 encoder for image captioning."""

import torch
from torch import nn

from src.models.registry import build_encoder


class CaptionEncoder(nn.Module):
    """
    Loads the trained ResNet50 encoder from the classification checkpoint.

    The encoder is frozen and outputs a 2048-dimensional feature vector
    for each input image.
    """

    def __init__(self, encoder):
        super().__init__()

        self.encoder = encoder
        self.feature_dim = encoder.feature_dim

        # Freeze all encoder parameters.
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        self.encoder.frozen = True
        self.encoder.eval()

    def forward(self, images):
        """Extract image features without calculating gradients."""

        with torch.no_grad():
            features = self.encoder(images)

        return features

    def train(self, mode=True):
        """
        Keep the frozen encoder in evaluation mode,
        even when the complete captioning model is training.
        """
        super().train(mode)
        self.encoder.eval()
        return self


def load_caption_encoder(checkpoint_path, device="cpu"):
    """
    Load the trained ResNet50 weights from a classification checkpoint.

    The classification head is excluded.
    Only the encoder weights are loaded.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    # Verify that the checkpoint contains the expected architecture.
    config = checkpoint.get("config", {})
    encoder_config = config.get("encoder", {})

    if encoder_config.get("name") != "resnet50":
        raise ValueError(
            "Expected a ResNet50 checkpoint, but found: "
            f"{encoder_config.get('name')}"
        )

    model_state = checkpoint.get("model_state")

    if model_state is None:
        raise KeyError("Checkpoint does not contain 'model_state'.")

    # Extract encoder weights and remove the "encoder." prefix.
    encoder_state = {
        key.removeprefix("encoder."): value
        for key, value in model_state.items()
        if key.startswith("encoder.")
    }

    if not encoder_state:
        raise ValueError("No encoder weights were found in the checkpoint.")

    # Build ResNet50 without downloading pretrained weights.
    # We will load our team's trained weights instead.
    encoder = build_encoder(
        name="resnet50",
        pretrained=False,
        freeze=True,
    )

    # Load the trained encoder weights.
    encoder.load_state_dict(encoder_state, strict=True)

    # Wrap it as a caption encoder.
    caption_encoder = CaptionEncoder(encoder)

    caption_encoder = caption_encoder.to(device)
    caption_encoder.eval()

    return caption_encoder
