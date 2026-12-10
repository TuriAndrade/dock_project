"""Unidirectional recurrent model for transaction histories."""

import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from .sequence_model import SequenceModel
from .lora import register_lora


class GRUModel(SequenceModel):
    def __init__(
        self,
        vocabulary_sizes: dict[str, int],
        categorical_fields: tuple[str, ...],
        categorical_dims: dict[str, int],
        n_continuous: int,
        model_dim: int = 64,
        continuous_dim: int = 16,
        sequence_pooling: str = "last",
        num_layers: int = 1,
        dropout: float = 0.1,
        head_hidden_dim: int | None = None,
        output_dim: int | None = 1,
    ) -> None:
        super().__init__(
            vocabulary_sizes=vocabulary_sizes,
            categorical_fields=categorical_fields,
            categorical_dims=categorical_dims,
            n_continuous=n_continuous,
            model_dim=model_dim,
            continuous_dim=continuous_dim,
            sequence_pooling=sequence_pooling,
            dropout=dropout,
            head_hidden_dim=head_hidden_dim,
            output_dim=output_dim,
        )

        self.gru = nn.GRU(
            input_size=model_dim,
            hidden_size=model_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def _contextualize(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        lengths = (~padding_mask).sum(dim=1).clamp_min(1).cpu()

        packed = pack_padded_sequence(
            x,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )

        packed, _ = self.gru(packed)

        x, _ = pad_packed_sequence(
            packed,
            batch_first=True,
            total_length=x.size(1),
        )

        return x

    def apply_lora(
        self,
        rank=4,
        alpha=None,
        targets=("ih", "hh"),
        gates=("r", "z", "n"),
    ):
        """Apply gate-wise LoRA to selected recurrent projections."""

        targets = tuple(targets)
        gates = tuple(gates)

        if (
            not targets
            or len(set(targets)) != len(targets)
            or set(targets) - {"ih", "hh"}
        ):
            raise ValueError("Invalid GRU LoRA targets.")

        if not gates or len(set(gates)) != len(gates) or set(gates) - {"r", "z", "n"}:
            raise ValueError("Invalid GRU gate targets.")

        blocks = tuple(i for i, name in enumerate(("r", "z", "n")) if name in gates)

        specs = [
            (
                self.gru,
                f"weight_{target}_l{layer}",
                3,
                blocks,
            )
            for layer in range(self.gru.num_layers)
            for target in targets
        ]

        return register_lora(self, specs, rank=rank, alpha=alpha)
