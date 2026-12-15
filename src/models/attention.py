
import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """
    Additive attention over spatial image features.
    """

    def __init__(self, feature_dim=2048, hidden_dim=512):
        super().__init__()

        self.feature_projection = nn.Linear(
            feature_dim, hidden_dim
        )

        self.hidden_projection = nn.Linear(
            hidden_dim, hidden_dim
        )

        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, features, hidden):
        """
        features: [B, 49, 2048]
        hidden:   [B, 512]

        Returns:
            context: [B, 2048]
            weights: [B, 49]
        """

        projected_features = self.feature_projection(features)

        projected_hidden = self.hidden_projection(hidden)
        projected_hidden = projected_hidden.unsqueeze(1)

        scores = self.score(
            torch.tanh(
                projected_features + projected_hidden
            )
        ).squeeze(-1)

        weights = torch.softmax(scores, dim=1)

        context = torch.sum(
            features * weights.unsqueeze(-1),
            dim=1
        )

        return context, weights
