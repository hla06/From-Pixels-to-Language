
"""Spatial ResNet50 encoder for Transformer image captioning."""

import torch
import torch.nn as nn

from src.models.caption_encoder import load_caption_encoder


class SpatialCaptionEncoder(nn.Module):
    """
    Extract spatial feature maps from the trained ResNet50.

    Input:
        images: [B, 3, 224, 224]

    Output:
        features: [B, 2048, 7, 7]
    """

    def __init__(self, caption_encoder):
        super().__init__()

        self.caption_encoder = caption_encoder
        self.feature_dim = caption_encoder.feature_dim

        # Freeze the complete visual encoder.
        for parameter in self.parameters():
            parameter.requires_grad = False

        self.eval()

    def forward(self, images):
        """Extract features before global average pooling."""

        with torch.no_grad():
            net = self.caption_encoder.encoder.net

            x = net.conv1(images)
            x = net.bn1(x)
            x = net.relu(x)
            x = net.maxpool(x)

            x = net.layer1(x)
            x = net.layer2(x)
            x = net.layer3(x)
            x = net.layer4(x)

        return x

    def train(self, mode=True):
        """Keep the frozen encoder in evaluation mode."""
        super().train(False)
        self.caption_encoder.eval()
        return self


def load_spatial_caption_encoder(checkpoint_path, device="cpu"):
    """Load the team's trained ResNet50 checkpoint."""

    caption_encoder = load_caption_encoder(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    spatial_encoder = SpatialCaptionEncoder(caption_encoder)

    spatial_encoder = spatial_encoder.to(device)
    spatial_encoder.eval()

    return spatial_encoder
