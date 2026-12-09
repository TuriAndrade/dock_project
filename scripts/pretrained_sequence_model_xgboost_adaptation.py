"""Tune XGBoost using pretrained sequence representations."""

from src.models import XGBoostModel
from scripts.pretrained_sequence_model_lightgbm_adaptation import main as run_adaptation


MODEL_NAME = "xgboost"

GRID = {
    "learning_rate": [0.01, 0.03, 0.1],
    "max_depth": [1, 2, 3, 5],
    "min_child_weight": [1.0, 3.0, 5.0, 10.0],
    "reg_lambda": [0.0, 1.0, 10.0],
}


def main():
    return run_adaptation(
        model_cls=XGBoostModel,
        model_name=MODEL_NAME,
        grid=GRID,
        fixed_params={},
    )


if __name__ == "__main__":
    main()
