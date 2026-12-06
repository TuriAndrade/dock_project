"""Independent tabular training trials and temporal data splitting."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from ..config import (
    CUTOFFS,
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    MAX_CONFIRMATION_DELAY,
    PREDICTION_HORIZON,
)
from ..data.generate_data import get_feature_columns
from ..data.tabular_dataloader import load_tabular_data
from ..models import TabularModel
from ..trainers import TabularTrainer, TabularTrainerConfig


def eligible_cutoffs() -> list[int]:
    cutoffs = sorted(
        c
        for c in CUTOFFS
        if c + PREDICTION_HORIZON + MAX_CONFIRMATION_DELAY <= DECISION_TIME
    )

    if len(cutoffs) < 2:
        raise ValueError("At least two eligible cutoffs are required.")

    return cutoffs


def load_tabular_split(data_seed, data_dir, *, final=False):
    data = load_tabular_data(seed=data_seed, data_dir=data_dir)
    cutoffs = eligible_cutoffs()

    eligible = data[data.label_available_at <= DECISION_TIME]

    train = eligible[eligible.cutoff.isin(cutoffs if final else cutoffs[:-1])]

    evaluation = (
        data[data.cutoff == DECISION_TIME]
        if final
        else eligible[eligible.cutoff == cutoffs[-1]]
    )

    features = get_feature_columns()

    def arrays(rows):
        if set(rows.target.unique()) != {0, 1}:
            raise ValueError("Each split must contain both classes.")

        return rows[features].to_numpy(), rows.target.to_numpy()

    return arrays(train), arrays(evaluation)


@dataclass
class TabularTraining:
    model_cls: type[TabularModel]
    model_params: dict
    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR
    verbose: bool = False

    def run(self) -> dict:
        (X, y), (X_val, y_val) = load_tabular_split(
            self.data_seed,
            self.data_dir,
        )

        model = self.model_cls(
            seed=self.seed,
            **self.model_params,
        )

        trainer = TabularTrainer(
            TabularTrainerConfig(
                model=model,
                verbose=self.verbose,
            )
        )

        result = trainer.fit(X, y, X_val, y_val)

        if not all(isfinite(v) for v in result["val_metrics"].values()):
            raise ValueError("Nonfinite validation metrics.")

        return {
            "model_params": dict(self.model_params),
            "seed": self.seed,
            "data_seed": self.data_seed,
            "n_train_samples": len(y),
            "n_val_samples": len(y_val),
            **result,
        }
