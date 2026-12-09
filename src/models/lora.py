"""Architecture-independent low-rank weight adaptation."""

from math import isfinite, sqrt

import torch
from torch import nn
from torch.nn.utils import parametrize


class LoRAWeight(nn.Module):
    """Independent low-rank updates for selected weight row blocks."""

    def __init__(
        self,
        weight,
        rank=4,
        alpha=None,
        num_blocks=1,
        target_blocks=None,
    ):
        super().__init__()

        if (
            weight.ndim != 2
            or type(num_blocks) is not int
            or num_blocks < 1
            or weight.size(0) % num_blocks
        ):
            raise ValueError("Invalid weight shape or number of blocks.")

        out_dim, in_dim = weight.shape
        block_dim = out_dim // num_blocks

        if type(rank) is not int or not 1 <= rank <= min(in_dim, block_dim):
            raise ValueError("Invalid LoRA rank.")

        alpha = rank if alpha is None else alpha

        if not isfinite(alpha) or alpha <= 0:
            raise ValueError("Alpha must be finite and positive.")

        targets = (
            tuple(range(num_blocks)) if target_blocks is None else tuple(target_blocks)
        )

        if (
            not targets
            or len(set(targets)) != len(targets)
            or any(type(i) is not int or not 0 <= i < num_blocks for i in targets)
        ):
            raise ValueError("Invalid target blocks.")

        self.rank = rank
        self.scale = alpha / rank
        self.num_blocks = num_blocks
        self.target_blocks = targets

        self.A = nn.Parameter(weight.new_empty(len(targets), rank, in_dim))

        self.B = nn.Parameter(weight.new_zeros(len(targets), block_dim, rank))

        nn.init.uniform_(
            self.A,
            -1 / sqrt(in_dim),
            1 / sqrt(in_dim),
        )

    def forward(self, weight):
        with torch.autocast(weight.device.type, enabled=False):
            updates = (self.B @ self.A) * self.scale

            blocks = list(weight.chunk(self.num_blocks, dim=0))

            for i, target in enumerate(self.target_blocks):
                blocks[target] = blocks[target] + updates[i]

            return torch.cat(blocks, dim=0)


def register_lora(model, specs, rank=4, alpha=None):
    """Freeze a model and register its specified LoRA parametrizations."""

    if any(isinstance(m, LoRAWeight) for m in model.modules()):
        raise ValueError("Model already contains LoRA adapters.")

    adapters = []

    for module, name, num_blocks, blocks in specs:
        if parametrize.is_parametrized(module, name):
            raise ValueError(f"Parameter {name} is already parametrized.")

        adapter = LoRAWeight(
            weight=getattr(module, name),
            rank=rank,
            alpha=alpha,
            num_blocks=num_blocks,
            target_blocks=blocks,
        )

        adapters.append((module, name, adapter))

    if not adapters:
        raise ValueError("No LoRA targets specified.")

    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)

    for module, name, adapter in adapters:
        parametrize.register_parametrization(module, name, adapter)

    return model


def merge_lora(model):
    """Merge LoRA updates into ordinary model weights in place."""

    for module in list(model.modules()):
        if not parametrize.is_parametrized(module):
            continue

        for name, parametrizations in list(module.parametrizations.items()):
            if not any(isinstance(p, LoRAWeight) for p in parametrizations):
                continue

            if len(parametrizations) != 1:
                raise ValueError("Cannot merge stacked parametrizations.")

            parametrize.remove_parametrizations(
                module,
                name,
                leave_parametrized=True,
            )

    return model
