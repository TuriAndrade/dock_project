from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..models import TabularModel
from .metrics import compute_metrics


@dataclass
class TabularTrainerConfig:
    model: TabularModel
    verbose: bool = True


class TabularTrainer:
    def __init__(self, config: TabularTrainerConfig):
        self.config = config
        self.model = config.model

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict:
        start = perf_counter()

        val_loss, best_iteration = self.model.fit(X, y, X_val, y_val)

        result = {
            "val_loss": val_loss,
            "best_iteration": best_iteration,
        }

        if X_val is not None:
            result["val_metrics"] = compute_metrics(y_val, self.model.predict(X_val))

        if self.config.verbose:
            elapsed = perf_counter() - start
            print(f"Training finished in {elapsed:.2f}s: {result}")

        return result

    def eval(self, X: np.ndarray, y: np.ndarray) -> dict:
        return {
            "metrics": compute_metrics(y, self.model.predict(X)),
            "n_samples": len(y),
        }

    def save(self, path) -> None:
        self.model.save(path)
