"""Shared embedding of heterogeneous transaction attributes."""

import torch
from torch import nn

from ..config import PAD_ID


class SequenceEmbedder(nn.Module):
    def __init__(
        self,
        vocabulary_sizes: dict[str, int],
        categorical_fields: tuple[str, ...],
        categorical_dims: dict[str, int],
        n_continuous: int,
        model_dim: int = 64,
        continuous_dim: int = 16,
        dropout: float = 0.1,
        padding_idx: int = PAD_ID,
    ) -> None:
        super().__init__()

        self.model_dim = model_dim
        self.categorical_fields = tuple(categorical_fields)

        self.categorical_embeddings = nn.ModuleDict(
            {
                field: nn.Embedding(
                    vocabulary_sizes[field],
                    categorical_dims[field],
                    padding_idx=padding_idx,
                )
                for field in self.categorical_fields
            }
        )

        self.continuous_projection = nn.Sequential(
            nn.Linear(n_continuous, continuous_dim),
            nn.GELU(),
        )

        input_dim = continuous_dim + sum(
            categorical_dims[field] for field in self.categorical_fields
        )

        self.projection = nn.Sequential(
            nn.Linear(input_dim, model_dim),
            nn.LayerNorm(model_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        categorical: torch.Tensor,
        continuous: torch.Tensor,
    ) -> torch.Tensor:
        features = [
            self.categorical_embeddings[field](categorical[..., i])
            for i, field in enumerate(self.categorical_fields)
        ]

        features.append(self.continuous_projection(continuous))

        return self.projection(torch.cat(features, dim=-1))
