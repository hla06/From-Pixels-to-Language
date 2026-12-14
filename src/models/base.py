from torch import nn


class Encoder(nn.Module):
    """Contract every backbone follows, so tasks can swap encoders freely.

    forward(x) returns [B, feature_dim]; gradcam_layer() returns the module
    whose activations Grad-CAM should use. `frozen` is set by build_encoder.
    """

    feature_dim: int
    frozen: bool = False
    # Task 2.1 (U-Net): channels of the maps returned by forward_features(), shallow -> deep.
    feature_channels: tuple = ()

    def gradcam_layer(self) -> nn.Module:
        raise NotImplementedError

    def forward_features(self, x):
        """List of 5 feature maps at strides 2, 4, 8, 16, 32 (shallow -> deep), used as U-Net
        skip connections. forward() keeps returning the pooled vector, so classification and
        Grad-CAM are untouched. Encoders that do not support it raise NotImplementedError."""
        raise NotImplementedError(f"{type(self).__name__} does not implement forward_features()")
