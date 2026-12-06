
import torch
import torch.nn as nn


class TransformerCaptioner(nn.Module):
    """
    Image captioning model using:
    - Frozen ResNet50 spatial encoder
    - Transformer decoder
    - Masked self-attention
    - Cross-attention with image features
    """

    def __init__(
        self,
        spatial_encoder,
        vocab_size,
        feature_dim=2048,
        d_model=512,
        nhead=8,
        num_layers=3,
        dim_feedforward=2048,
        dropout=0.1,
        max_length=60,
        pad_idx=0,
    ):
        super().__init__()

        self.spatial_encoder = spatial_encoder
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_length = max_length
        self.pad_idx = pad_idx

        # Freeze the visual encoder.
        for parameter in self.spatial_encoder.parameters():
            parameter.requires_grad = False

        self.spatial_encoder.eval()

        # Project ResNet50 features into Transformer dimension.
        self.image_projection = nn.Linear(
            feature_dim, d_model
        )

        # Convert token IDs into embeddings.
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_idx,
        )

        # Learnable positional embeddings.
        self.position_embedding = nn.Embedding(
            max_length, d_model
        )

        # Transformer decoder layer.
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
        )

        self.dropout = nn.Dropout(dropout)

        # Predict the next word.
        self.output_layer = nn.Linear(
            d_model, vocab_size
        )

    def train(self, mode=True):
        """Keep the frozen ResNet50 in evaluation mode."""
        super().train(mode)
        self.spatial_encoder.eval()
        return self

    def extract_features(self, images):
        """Extract spatial image features from ResNet50."""

        with torch.no_grad():
            features = self.spatial_encoder(images)

        # [B, 2048, 7, 7] -> [B, 49, 2048]
        if features.dim() == 4:
            features = features.flatten(2).transpose(1, 2)

        return features

    def create_causal_mask(self, seq_length, device):
        """Prevent each word from attending to future words."""

        return torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    def forward_from_features(self, features, captions):
        """
        Training using cached spatial image features.

        features: [B, 49, 2048]
        captions: [B, T]

        Returns:
            logits: [B, T-1, vocab_size]
        """

        batch_size, seq_length = captions.shape

        # Project image features into Transformer dimension.
        memory = self.image_projection(features)

        # Teacher forcing: use all tokens except the last.
        input_tokens = captions[:, :-1]

        target_length = input_tokens.size(1)

        # Check positional embedding length.
        if target_length > self.max_length:
            raise ValueError(
                f"Caption sequence too long: {target_length}, "
                f"maximum allowed: {self.max_length}"
            )

        # Token embeddings.
        positions = torch.arange(
            target_length,
            device=captions.device,
        ).unsqueeze(0).expand(batch_size, -1)

        embeddings = self.token_embedding(input_tokens)

        positional_embeddings = self.position_embedding(positions)

        target = embeddings + positional_embeddings
        target = self.dropout(target)

        # Causal mask prevents looking at future tokens.
        causal_mask = self.create_causal_mask(
            target_length,
            captions.device,
        )

        # Ignore padding tokens in self-attention.
        padding_mask = input_tokens.eq(self.pad_idx)

        # Transformer decoder.
        outputs = self.transformer_decoder(
            tgt=target,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )

        logits = self.output_layer(outputs)

        return logits

    def forward(self, images, captions):
        """Training using input images."""

        features = self.extract_features(images)

        return self.forward_from_features(
            features,
            captions,
        )

    @torch.no_grad()
    def generate(
        self,
        images,
        start_token_id,
        end_token_id,
        max_length=60,
    ):
        """Generate captions using autoregressive greedy decoding."""

        self.eval()

        features = self.extract_features(images)

        memory = self.image_projection(features)

        batch_size = images.size(0)
        device = images.device

        # Begin every caption with <start>.
        generated = torch.full(
            (batch_size, 1),
            start_token_id,
            dtype=torch.long,
            device=device,
        )

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device,
        )

        for _ in range(min(max_length - 1, self.max_length - 1)):

            current_length = generated.size(1)

            # Avoid exceeding positional embedding capacity.
            if current_length > self.max_length:
                break

            positions = torch.arange(
                current_length,
                device=device,
            ).unsqueeze(0).expand(batch_size, -1)

            embeddings = self.token_embedding(generated)

            positional_embeddings = self.position_embedding(
                positions
            )

            target = embeddings + positional_embeddings

            causal_mask = self.create_causal_mask(
                current_length,
                device,
            )

            outputs = self.transformer_decoder(
                tgt=target,
                memory=memory,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=None,
            )

            logits = self.output_layer(outputs[:, -1, :])

            next_tokens = logits.argmax(dim=-1)

            # Keep completed captions finished.
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, end_token_id),
                next_tokens,
            )

            generated = torch.cat(
                [generated, next_tokens.unsqueeze(1)],
                dim=1,
            )

            finished |= next_tokens.eq(end_token_id)

            if finished.all():
                break

        # Remove the initial <start> token.
        return generated[:, 1:]
