
"""Image captioning model using a frozen CNN encoder and an LSTM decoder."""

import torch
from torch import nn


class ImageCaptioner(nn.Module):
    """
    Combines a frozen image encoder with a trainable LSTM decoder.

    The encoder extracts image features.
    The LSTM generates a caption one word at a time.
    """

    def __init__(
        self,
        encoder,
        vocab_size,
        embedding_dim=256,
        hidden_dim=512,
        dropout=0.5,
    ):
        super().__init__()

        self.encoder = encoder
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        # Convert image features into the LSTM's initial hidden state.
        self.feature_to_hidden = nn.Linear(
            self.encoder.feature_dim,
            hidden_dim,
        )

        # Convert image features into the LSTM's initial cell state.
        self.feature_to_cell = nn.Linear(
            self.encoder.feature_dim,
            hidden_dim,
        )

        # Convert word IDs into dense word vectors.
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0,
        )

        # LSTM processes the caption sequence.
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

        # Predict the next word from each LSTM output.
        self.output_layer = nn.Linear(
            hidden_dim,
            vocab_size,
        )

    def forward_from_features(self, features, captions):
        """
        Training forward pass using cached image features.

        features: [B, 2048]
        captions: [B, T]

        Returns:
            logits: [B, T-1, vocab_size]
        """

        # Initialize the LSTM using cached image features.
        hidden = torch.tanh(
            self.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            self.feature_to_cell(features)
        ).unsqueeze(0)

        # Ignore the final token as input.
        input_tokens = captions[:, :-1]

        # Convert input word IDs into embeddings.
        embeddings = self.embedding(input_tokens)

        # Generate hidden representations.
        outputs, _ = self.lstm(
            embeddings,
            (hidden, cell),
        )

        # Predict the next word at every position.
        outputs = self.dropout(outputs)
        logits = self.output_layer(outputs)

        return logits

    def forward(self, images, captions):
        """
        Training forward pass using images.

        images:   [B, 3, 224, 224]
        captions: [B, T]

        Returns:
            logits: [B, T-1, vocab_size]
        """

        # Extract image features using the frozen encoder.
        features = self.encoder(images)

        # Reuse the cached-feature training implementation.
        return self.forward_from_features(features, captions)

    @torch.no_grad()
    def generate(
        self,
        images,
        start_token_id,
        end_token_id,
        max_length=40,
    ):
        """
        Generate captions using greedy decoding.
        """

        self.eval()

        # Extract image features.
        features = self.encoder(images)

        hidden = torch.tanh(
            self.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            self.feature_to_cell(features)
        ).unsqueeze(0)

        batch_size = images.size(0)
        device = images.device

        # Start every caption with the START token.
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

            # Embed the current word.
            embeddings = self.embedding(current_tokens)

            # Predict the next word.
            outputs, (hidden, cell) = self.lstm(
                embeddings,
                (hidden, cell),
            )

            logits = self.output_layer(outputs[:, -1, :])

            # Select the most likely next word.
            next_tokens = logits.argmax(dim=-1)

            # Keep finished captions finished.
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, end_token_id),
                next_tokens,
            )

            generated.append(next_tokens)

            # Check which captions have reached END.
            finished |= next_tokens.eq(end_token_id)

            if finished.all():
                break

            current_tokens = next_tokens.unsqueeze(1)

        if not generated:
            return torch.empty(
                (batch_size, 0),
                dtype=torch.long,
                device=device,
            )

        return torch.stack(generated, dim=1)
