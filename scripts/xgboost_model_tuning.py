"""XGBoost tuning and final evaluation."""

from src.models import XGBoostModel
from scripts.utils import run_tabular_tuning

MODEL_NAME = "xgboost"
GRID = {
    "learning_rate": [0.03, 0.1],
    "max_depth": [2, 4],
    "min_child_weight": [1.0, 3.0],
}
FIXED_PARAMS = {
    "n_estimators": 2000,
    "early_stopping_rounds": 50,
    "reg_lambda": 1.0,
}


def main():
    return run_tabular_tuning(MODEL_NAME, XGBoostModel, GRID, FIXED_PARAMS)


if __name__ == "__main__":
    main()
