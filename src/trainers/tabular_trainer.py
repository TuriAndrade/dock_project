from dataclasses import dataclass
from pathlib import Path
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

    def eval(
        self,
        X: np.ndarray,
        y: np.ndarray,
        plots_path: str | Path | None = None,
        predictions_path: str | Path | None = None,
    ) -> dict:
        predictions = self.model.predict(X)
        metrics = compute_metrics(y, predictions)

        result = {
            "metrics": metrics,
            "n_samples": len(y),
        }

        if plots_path is not None:
            from .plots import save_evaluation_plots

            save_evaluation_plots(
                y,
                predictions,
                plots_path,
                title=type(self.model).__name__,
                metrics=metrics,
            )

            result["plots_path"] = str(plots_path)

        if predictions_path is not None:
            predictions_path = Path(predictions_path)
            predictions_path.parent.mkdir(parents=True, exist_ok=True)

            with predictions_path.open("wb") as file:
                np.savez_compressed(
                    file,
                    y_true=y,
                    y_pred=predictions,
                )

            result["predictions_path"] = str(predictions_path)

        return result

    def save(self, path) -> None:
        self.model.save(path)
