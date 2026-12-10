"""Base class for neural sequence models."""

from abc import ABC, abstractmethod

import torch
from torch import nn

from .sequence_embedder import SequenceEmbedder
from .sequence_pooling import SequencePooling


class SequenceModel(nn.Module, ABC):
    def __init__(
        self,
        vocabulary_sizes: dict[str, int],
        categorical_fields: tuple[str, ...],
        categorical_dims: dict[str, int],
        n_continuous: int,
        model_dim: int = 64,
        continuous_dim: int = 16,
        sequence_pooling: str = "mean",
        dropout: float = 0.1,
        head_hidden_dim: int | None = None,
        output_dim: int | None = 1,
    ) -> None:
        super().__init__()

        self.model_dim = model_dim

        self.sequence_embedder = SequenceEmbedder(
            vocabulary_sizes=vocabulary_sizes,
            categorical_fields=categorical_fields,
            categorical_dims=categorical_dims,
            n_continuous=n_continuous,
            model_dim=model_dim,
            continuous_dim=continuous_dim,
            dropout=dropout,
        )

        self.sequence_pooling = SequencePooling(model_dim, sequence_pooling)

        hidden_dim = model_dim if head_hidden_dim is None else head_hidden_dim

        self.head = (
            nn.Identity()
            if output_dim is None
            else nn.Sequential(
                nn.LayerNorm(self.embedding_dim),
                nn.Linear(self.embedding_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )
        )

    @property
    def embedding_dim(self) -> int:
        return self.sequence_pooling.output_dim

    @abstractmethod
    def _contextualize(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor: ...

    def encode_tokens(
        self,
        categorical: torch.Tensor,
        continuous: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.sequence_embedder(categorical, continuous)

        if x.size(1) == 0:
            return x

        x = self._contextualize(x, padding_mask)

        return x.masked_fill(padding_mask.unsqueeze(-1), 0)

    def encode(
        self,
        categorical: torch.Tensor,
        continuous: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.encode_tokens(categorical, continuous, padding_mask)

        return self.sequence_pooling(x, padding_mask)

    def forward(
        self,
        categorical: torch.Tensor,
        continuous: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.head(self.encode(categorical, continuous, padding_mask))

    def apply_lora(self, rank=4, alpha=None, **kwargs):
        raise NotImplementedError(f"LoRA is not implemented for {type(self).__name__}.")
