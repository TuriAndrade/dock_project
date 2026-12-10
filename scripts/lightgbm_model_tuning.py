"""LightGBM tuning and final evaluation."""

from src.models import LightGBMModel
from scripts.utils import run_tabular_tuning

MODEL_NAME = "lightgbm"
GRID = {
    "learning_rate": [0.03, 0.1],
    "num_leaves": [7, 15],
    "min_child_samples": [10, 30],
}
FIXED_PARAMS = {
    "n_estimators": 2000,
    "early_stopping_rounds": 50,
    "max_depth": 5,
    "reg_lambda": 1.0,
}


def main():
    return run_tabular_tuning(MODEL_NAME, LightGBMModel, GRID, FIXED_PARAMS)


if __name__ == "__main__":
    main()
