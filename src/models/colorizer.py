"""U-Net colorizer (Task 2.1): a Milestone 1 encoder + a decoder with skip connections.

Input : grayscale image repeated to 3 channels and ImageNet-normalised (what the encoders expect).
Output: RGB image in [0, 1] (sigmoid), same height/width as the input.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.models.base import Encoder
from src.models.registry import build_encoder

DEFAULT_DECODER_CHANNELS = (256, 128, 64, 32)


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    """Upsample the deeper map to the skip's size, concatenate, then two 3x3 convs."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = _conv_block(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class Colorizer(nn.Module):
    """encoder.forward_features() -> 4 UpBlocks (strides 32 -> 2) -> upsample to full size,
    concatenate the input image for fine detail -> conv block -> 1x1 conv -> sigmoid."""

    def __init__(self, encoder: Encoder, out_channels: int = 3,
                 decoder_channels=DEFAULT_DECODER_CHANNELS):
        super().__init__()
        chans = list(encoder.feature_channels)
        if len(chans) != 5 or len(decoder_channels) != 4:
            raise ValueError("Colorizer needs an encoder with 5 feature maps (feature_channels) "
                             f"and 4 decoder channel sizes; got {chans} and {tuple(decoder_channels)}")
        self.encoder = encoder
        skips = chans[:-1][::-1]  # deepest skip first
        blocks, in_ch = [], chans[-1]
        for skip_ch, out_ch in zip(skips, decoder_channels):
            blocks.append(UpBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch
        self.up_blocks = nn.ModuleList(blocks)
        self.final = _conv_block(in_ch + 3, decoder_channels[-1])  # +3: the input image itself
        self.out = nn.Conv2d(decoder_channels[-1], out_channels, 1)

    def forward(self, x):
        if self.encoder.frozen:  # fixed feature extractor: no graph, less memory
            with torch.no_grad():
                feats = self.encoder.forward_features(x)
        else:
            feats = self.encoder.forward_features(x)
        d = feats[-1]
        for block, skip in zip(self.up_blocks, feats[-2::-1]):  # skips: strides 16, 8, 4, 2
            d = block(d, skip)
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = self.final(torch.cat([d, x], dim=1))
        return torch.sigmoid(self.out(d))

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.encoder.frozen:
            self.encoder.eval()  # frozen encoder: keep BatchNorm statistics fixed
        return self


def load_encoder_weights(encoder: Encoder, checkpoint_path: str) -> None:
    """Load the `encoder.*` part of a Milestone 1 classification checkpoint (the head is ignored)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    prefix = "encoder."
    state = {k[len(prefix):]: v for k, v in ckpt["model_state"].items() if k.startswith(prefix)}
    if not state:
        raise ValueError(f"{checkpoint_path} has no 'encoder.*' weights; is it a classification checkpoint?")
    encoder.load_state_dict(state)  # strict: a wrong architecture fails loudly


def build_colorizer(cfg: dict) -> Colorizer:
    """cfg['encoder']: name, pretrained (ImageNet), freeze, checkpoint (M1 weights, or null for random init)."""
    enc = cfg["encoder"]
    encoder = build_encoder(enc["name"], pretrained=enc.get("pretrained", False),
                            freeze=enc.get("freeze", False))
    if enc.get("checkpoint"):
        load_encoder_weights(encoder, enc["checkpoint"])
    channels = tuple(cfg.get("decoder", {}).get("channels", DEFAULT_DECODER_CHANNELS))
    return Colorizer(encoder, out_channels=3, decoder_channels=channels)


def load_colorizer(path: str, device: str = "cpu"):
    """Rebuild a trained Colorizer from its checkpoint. Returns (model in eval mode, stored config)."""
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    arch = {**cfg, "encoder": {**cfg["encoder"], "pretrained": False, "freeze": False,
                               "checkpoint": None}}  # weights come from model_state below
    model = build_colorizer(arch)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), cfg
