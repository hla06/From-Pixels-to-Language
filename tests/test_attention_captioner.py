
import torch
import torch.nn as nn

from src.models.registry import build_encoder
from src.models.attention_captioner import AttentionCaptioner

# Build ResNet50
base_encoder = build_encoder(
    name="resnet50",
    pretrained=False,
    freeze=True,
)

# Extract spatial feature layers
spatial_encoder = nn.Sequential(
    *list(base_encoder.net.children())[:-2]
)

# Build Attention-LSTM
model = AttentionCaptioner(
    spatial_encoder=spatial_encoder,
    vocab_size=1978,
)

# Dummy input
images = torch.randn(2, 3, 224, 224)
captions = torch.randint(0, 1978, (2, 12))

# Test training forward pass
logits = model(images, captions)

print("Training output:", logits.shape)

# Test caption generation
generated = model.generate(
    images,
    start_token_id=2,
    end_token_id=3,
    max_length=40,
)

print("Generated captions:", generated.shape)

# Check frozen encoder
print(
    "Encoder frozen:",
    all(not p.requires_grad for p in model.spatial_encoder.parameters())
)
