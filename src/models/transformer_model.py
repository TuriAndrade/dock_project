"""Bidirectional Transformer for transaction histories."""

import math

import torch
from torch import nn

from .sequence_model import SequenceModel
from .lora import register_lora


def sinusoidal_encoding(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    length, dim = x.shape[-2:]

    positions = torch.arange(length, device=x.device, dtype=torch.float32)

    frequencies = torch.arange(0, dim, 2, device=x.device, dtype=torch.float32)

    frequencies = torch.exp(-math.log(base) * frequencies / dim)

    angles = positions[:, None] * frequencies[None, :]

    pe = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

    return pe[:, :dim].to(dtype=x.dtype)


class TransformerModel(SequenceModel):
    def __init__(
        self,
        vocabulary_sizes: dict[str, int],
        categorical_fields: tuple[str, ...],
        categorical_dims: dict[str, int],
        n_continuous: int,
        model_dim: int = 64,
        continuous_dim: int = 16,
        sequence_pooling: str = "mean",
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_ratio: int = 4,
        dropout: float = 0.1,
        norm_first: bool = True,
        positional_encoding: str = "none",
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

        if num_heads < 1 or model_dim % num_heads:
            raise ValueError("model_dim must be divisible by a positive num_heads.")

        if num_layers < 1 or ffn_ratio < 1:
            raise ValueError("num_layers and ffn_ratio must be positive.")

        if positional_encoding not in ("none", "sinusoidal"):
            raise ValueError(f"Unknown positional encoding: {positional_encoding}")

        self.positional_encoding = positional_encoding

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=model_dim,
                    nhead=num_heads,
                    dim_feedforward=model_dim * ffn_ratio,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=norm_first,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(model_dim) if norm_first else nn.Identity()

    def _contextualize(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.positional_encoding == "sinusoidal":
            x = x + sinusoidal_encoding(x)

        # Keep one attention key visible for empty histories.
        attention_mask = padding_mask.clone()
        attention_mask[:, 0] = False

        for layer in self.layers:
            x = layer(x, src_key_padding_mask=attention_mask)

        return self.norm(x)

    def apply_lora(
        self,
        rank=4,
        alpha=None,
        targets=("q", "v"),
    ):
        """Apply LoRA to selected attention and FFN projections."""

        targets = tuple(targets)

        if (
            not targets
            or len(set(targets)) != len(targets)
            or set(targets) - {"q", "k", "v", "o", "ffn1", "ffn2"}
        ):
            raise ValueError("Invalid Transformer LoRA targets.")

        blocks = tuple(i for i, name in enumerate(("q", "k", "v")) if name in targets)

        specs = []

        for layer in self.layers:
            if blocks:
                specs.append((layer.self_attn, "in_proj_weight", 3, blocks))

            if "o" in targets:
                specs.append((layer.self_attn.out_proj, "weight", 1, (0,)))

            if "ffn1" in targets:
                specs.append((layer.linear1, "weight", 1, (0,)))

            if "ffn2" in targets:
                specs.append((layer.linear2, "weight", 1, (0,)))

        return register_lora(self, specs, rank=rank, alpha=alpha)
