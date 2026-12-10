"""Hierarchical Transformer tuning and final evaluation."""

from src.models import TransformerModel
from scripts.utils import run_sequence_tuning

MODEL_NAME = "transformer"
GRID = {
    "model_dim": [32, 64, 128],
    "num_layers": [1, 2],
    "dropout": [0.1],
    "lr": [3e-4, 1e-3],
}
WINDOW_SIZES = [30, 60, None]
FIXED_PARAMS = {
    "num_heads": 4,
    "ffn_ratio": 4,
    "sequence_pooling": "mean",
    "norm_first": True,
    "positional_encoding": "none",
}


def main():
    return run_sequence_tuning(
        MODEL_NAME, TransformerModel, GRID, FIXED_PARAMS, WINDOW_SIZES
    )


if __name__ == "__main__":
    main()
