"""Mask-aware aggregation of right-padded event sequences."""

import torch
from torch import nn


class SequencePooling(nn.Module):
    def __init__(
        self,
        model_dim: int,
        mode: str = "mean",
    ) -> None:
        super().__init__()

        if mode not in ("mean", "max", "last", "mean_last"):
            raise ValueError(f"Unknown pooling mode: {mode}")

        self.model_dim = model_dim
        self.mode = mode

    @property
    def output_dim(self) -> int:
        return self.model_dim * (2 if self.mode == "mean_last" else 1)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x.size(1) == 0:
            return x.new_zeros(x.size(0), self.output_dim)

        lengths = (~padding_mask).sum(dim=1, keepdim=True)

        if self.mode == "max":
            z = x.masked_fill(padding_mask.unsqueeze(-1), -torch.inf).amax(dim=1)

            return z.masked_fill(lengths == 0, 0)

        if self.mode in ("mean", "mean_last"):
            mean = x.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)

            mean = mean / lengths.clamp_min(1)

            if self.mode == "mean":
                return mean

        last = x[
            torch.arange(x.size(0), device=x.device),
            lengths.squeeze(1).clamp_min(1) - 1,
        ]

        last = last.masked_fill(lengths == 0, 0)

        return torch.cat((mean, last), dim=-1) if self.mode == "mean_last" else last
