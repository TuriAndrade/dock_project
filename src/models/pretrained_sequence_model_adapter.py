"""Downstream adaptation of pretrained sequence encoders."""

from copy import deepcopy

import torch
from torch import nn

from ..config import DECISION_TIME
from .sequence_model import SequenceModel
from .gru_model import GRUModel
from .transformer_model import TransformerModel
from .lora import LoRAWeight


def load_pretrained_encoder(
    checkpoint_path,
    preprocessor,
    data_seed,
    model_cls=None,
    checkpoint_epoch=None,
    dropout=None,
):
    """Reconstruct and validate a pretrained sequence encoder."""

    from ..tuning.sequence_training import build_sequence_model

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    metadata = checkpoint["metadata"]

    models = {
        "GRUModel": GRUModel,
        "TransformerModel": TransformerModel,
    }

    if model_cls is None:
        model_cls = models[metadata["model"]]

    if metadata["model"] != model_cls.__name__:
        raise ValueError("Checkpoint architecture mismatch.")

    if metadata["data_seed"] != data_seed:
        raise ValueError("Checkpoint data seed mismatch.")

    if metadata["decision_time"] != DECISION_TIME:
        raise ValueError("Checkpoint decision time mismatch.")

    if checkpoint_epoch is not None and metadata["epoch"] != checkpoint_epoch:
        raise ValueError("Checkpoint epoch mismatch.")

    saved = metadata["preprocessing"]

    if (
        tuple(saved["categorical_fields"]) != tuple(preprocessor.categorical_fields)
        or tuple(saved["continuous_fields"]) != tuple(preprocessor.continuous_fields)
        or saved["time_scale"] != preprocessor.time_scale
        or saved["value_mean"] != preprocessor.value_mean
        or saved["value_std"] != preprocessor.value_std
        or saved["value_floor"] != preprocessor.value_floor
        or saved["vocabularies"]
        != {k: v.tolist() for k, v in preprocessor.vocabularies.items()}
    ):
        raise ValueError("Checkpoint preprocessing mismatch.")

    model_params = deepcopy(metadata["model_params"])
    model_params["output_dim"] = None

    if dropout is not None:
        model_params["dropout"] = dropout
        model_params["embedding_params"]["dropout"] = dropout

    model = build_sequence_model(
        model_cls=model_cls,
        preprocessor=preprocessor,
        model_params=model_params,
    )

    model.load_state_dict(
        checkpoint["encoder_state_dict"],
        strict=True,
    )

    return model, model_params, metadata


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
