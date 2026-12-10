"""Transformer self-supervised pretraining grid."""

from src.models import TransformerModel
from scripts.transformer_model_tuning import FIXED_PARAMS
from scripts.utils import run_pretraining

MODEL_NAME = "transformer"
GRID = {
    "model_dim": [32, 64, 128],
    "num_layers": [1, 2],
    "dropout": [0.1],
    "lr": [3e-4, 1e-3],
    "objective": ["infonce", "vicreg", "statistics"],
}


def main():
    return run_pretraining(MODEL_NAME, TransformerModel, GRID, FIXED_PARAMS)


if __name__ == "__main__":
    main()
