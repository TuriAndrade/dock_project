import lightgbm as lgb
import numpy as np

from sklearn.metrics import log_loss

from ..config import DEFAULT_SEED
from .tabular_model import TabularModel


class LightGBMModel(TabularModel):
    def __init__(
        self,
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        reg_lambda=0.0,
        early_stopping_rounds=50,
        n_jobs=-1,
        seed=DEFAULT_SEED,
    ):
        self.early_stopping_rounds = early_stopping_rounds

        self.model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=-1,
        )

    def fit(self, X, y, X_val=None, y_val=None):
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Training labels must contain both classes.")

        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both validation inputs and labels.")

        kwargs = {}
        has_val = X_val is not None

        if has_val:
            kwargs["eval_set"] = [(X_val, y_val)]
            kwargs["eval_metric"] = "binary_logloss"

            if self.early_stopping_rounds > 0:
                kwargs["callbacks"] = [
                    lgb.early_stopping(
                        self.early_stopping_rounds,
                        verbose=False,
                    )
                ]

        self.model.fit(X, y, **kwargs)

        best_iteration = self.model.best_iteration_ or self.model.n_estimators_

        val_loss = (
            log_loss(y_val, self.predict(X_val), labels=[0, 1]) if has_val else None
        )

        return val_loss, int(best_iteration)

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]
