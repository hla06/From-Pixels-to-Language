
import torch
import torch.nn as nn

from src.models.attention import BahdanauAttention


class AttentionCaptioner(nn.Module):
    """
    Image captioning model using:
    - Frozen ResNet50 spatial encoder
    - Bahdanau attention
    - LSTM decoder
    """

    def __init__(
        self,
        spatial_encoder,
        vocab_size,
        feature_dim=2048,
        embedding_dim=256,
        hidden_dim=512,
        dropout=0.5,
    ):
        super().__init__()

        self.spatial_encoder = spatial_encoder
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim

        # Freeze the visual encoder.
        for parameter in self.spatial_encoder.parameters():
            parameter.requires_grad = False

        self.spatial_encoder.eval()

        # Attention module.
        self.attention = BahdanauAttention(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
        )

        # Convert image features into initial LSTM states.
        self.feature_to_hidden = nn.Linear(
            feature_dim, hidden_dim
        )

        self.feature_to_cell = nn.Linear(
            feature_dim, hidden_dim
        )

        # Word embedding.
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0,
        )

        # LSTM receives both word embedding and visual context.
        self.lstm = nn.LSTM(
            input_size=embedding_dim + feature_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        self.output_layer = nn.Linear(
            hidden_dim,
            vocab_size,
        )

    # Keep the frozen ResNet50 in evaluation mode.
    def train(self, mode=True):
        super().train(mode)
        self.spatial_encoder.eval()
        return self

    def extract_features(self, images):
        """Extract spatial image features."""
        with torch.no_grad():
            features = self.spatial_encoder(images)

        # [B, 2048, 7, 7] -> [B, 49, 2048]
        features = features.flatten(2).transpose(1, 2)

        return features

    def forward_from_features(self, features, captions):
        """
        features: [B, 49, 2048]
        captions: [B, T]

        Returns:
            logits: [B, T-1, vocab_size]
        """

        # Mean visual feature initializes the LSTM.
        global_features = features.mean(dim=1)

        hidden = torch.tanh(
            self.feature_to_hidden(global_features)
        ).unsqueeze(0)

        cell = torch.tanh(
            self.feature_to_cell(global_features)
        ).unsqueeze(0)

        input_tokens = captions[:, :-1]
        embeddings = self.embedding(input_tokens)

        outputs = []

        # Generate one word prediction at each step.
        for t in range(input_tokens.size(1)):

            # Attend to image regions using current hidden state.
            context, attention_weights = self.attention(
                features,
                hidden[-1],
            )

            # Combine word embedding and visual context.
            step_input = torch.cat(
                [embeddings[:, t, :], context],
                dim=1,
            ).unsqueeze(1)

            step_output, (hidden, cell) = self.lstm(
                step_input,
                (hidden, cell),
            )

            outputs.append(step_output)

        outputs = torch.cat(outputs, dim=1)
        outputs = self.dropout(outputs)

        logits = self.output_layer(outputs)

        return logits

    def forward(self, images, captions):
        features = self.extract_features(images)

        return self.forward_from_features(
            features, captions
        )

    @torch.no_grad()
    def generate(
        self,
        images,
        start_token_id,
        end_token_id,
        max_length=40,
    ):
        self.eval()

        features = self.extract_features(images)

        global_features = features.mean(dim=1)

        hidden = torch.tanh(
            self.feature_to_hidden(global_features)
        ).unsqueeze(0)

        cell = torch.tanh(
            self.feature_to_cell(global_features)
        ).unsqueeze(0)

        batch_size = images.size(0)
        device = images.device

        current_tokens = torch.full(
            (batch_size, 1),
            start_token_id,
            dtype=torch.long,
            device=device,
        )

        generated = []

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device,
        )

        for _ in range(max_length):

            context, attention_weights = self.attention(
                features,
                hidden[-1],
            )

            embeddings = self.embedding(current_tokens)

            step_input = torch.cat(
                [embeddings, context.unsqueeze(1)],
                dim=-1,
            )

            outputs, (hidden, cell) = self.lstm(
                step_input,
                (hidden, cell),
            )

            logits = self.output_layer(outputs[:, -1, :])

            next_tokens = logits.argmax(dim=-1)

            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, end_token_id),
                next_tokens,
            )

            generated.append(next_tokens)

            finished |= next_tokens.eq(end_token_id)

            if finished.all():
                break

            current_tokens = next_tokens.unsqueeze(1)

        return torch.stack(generated, dim=1)
