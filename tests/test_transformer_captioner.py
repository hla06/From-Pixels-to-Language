import torch
import torch.nn as nn

from src.models.transformer_captioner import TransformerCaptioner


class DummyEncoder(nn.Module):
    def forward(self, images):
        # Simulate ResNet50 spatial features
        return torch.randn(images.size(0), 2048, 7, 7)


def test_transformer_captioner():
    batch_size = 2
    vocab_size = 1978
    seq_length = 10

    encoder = DummyEncoder()

    model = TransformerCaptioner(
        spatial_encoder=encoder,
        vocab_size=vocab_size,
        feature_dim=2048,
        d_model=512,
        nhead=8,
        num_layers=3,
        max_length=40,
        pad_idx=0,
    )

    images = torch.randn(batch_size, 3, 224, 224)

    captions = torch.randint(
        4, vocab_size, (batch_size, seq_length)
    )

    captions[:, 0] = 2  # <start>

    # Test training forward pass
    logits = model(images, captions)

    assert logits.shape == (
        batch_size,
        seq_length - 1,
        vocab_size,
    )

    # Test caption generation
    generated = model.generate(
        images,
        start_token_id=2,
        end_token_id=3,
        max_length=10,
    )

    assert generated.shape[0] == batch_size

    print("Transformer forward pass: PASSED")
    print("Transformer generation: PASSED")
    print("Logits shape:", logits.shape)
    print("Generated shape:", generated.shape)


if __name__ == "__main__":
    test_transformer_captioner()