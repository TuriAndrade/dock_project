"""Downstream adaptation of pretrained sequence encoders."""

from torch import nn

from .sequence_model import SequenceModel
from .lora import LoRAWeight


def build_head(
    input_dim,
    head_type,
    hidden_dim=None,
    dropout=0.1,
    output_dim=1,
):
    if head_type == "identity":
        return nn.Identity()

    if head_type == "linear":
        return nn.Linear(input_dim, output_dim)

    if head_type == "mlp":
        hidden_dim = input_dim if hidden_dim is None else hidden_dim

        return nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    raise ValueError(f"Unknown head type: {head_type}")


def configure_adaptation(
    model: SequenceModel,
    adaptation_params: dict,
    head_params: dict,
) -> SequenceModel:
    """Configure encoder trainability and attach a downstream head."""

    adaptation_params = dict(adaptation_params)
    head_params = dict(head_params)

    method = adaptation_params.pop("method")
    head_type = head_params.pop("type")

    if method not in ("frozen", "lora", "full"):
        raise ValueError(f"Unknown adaptation method: {method}")

    if method != "lora" and adaptation_params:
        raise ValueError("Unexpected adaptation parameters.")

    if any(isinstance(m, LoRAWeight) for m in model.modules()):
        raise ValueError("Expected a model without existing LoRA adapters.")

    reference = next(model.parameters())

    head = build_head(
        input_dim=model.embedding_dim,
        head_type=head_type,
        **head_params,
    ).to(
        device=reference.device,
        dtype=reference.dtype,
    )

    if method == "lora":
        model.apply_lora(**adaptation_params)

    else:
        model.requires_grad_(method == "full")
        model.zero_grad(set_to_none=True)

    model.head = head
    model.head.train(model.training)

    return model
