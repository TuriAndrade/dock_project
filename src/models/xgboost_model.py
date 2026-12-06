import numpy as np
import xgboost as xgb

from sklearn.metrics import log_loss

from ..config import DEFAULT_SEED
from .tabular_model import TabularModel


class XGBoostModel(TabularModel):
    def __init__(
        self,
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=1.0,
        reg_lambda=1.0,
        early_stopping_rounds=50,
        n_jobs=-1,
        seed=DEFAULT_SEED,
    ):
        self.early_stopping_rounds = early_stopping_rounds

        self.model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            reg_lambda=reg_lambda,
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=0,
        )

    def fit(self, X, y, X_val=None, y_val=None):
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Training labels must contain both classes.")

        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both validation inputs and labels.")

        has_val = X_val is not None
        use_early_stopping = has_val and self.early_stopping_rounds > 0

        self.model.set_params(
            early_stopping_rounds=(
                self.early_stopping_rounds if use_early_stopping else None
            )
        )

        self.model.fit(
            X,
            y,
            eval_set=[(X_val, y_val)] if has_val else None,
            verbose=False,
        )

        best_iteration = (
            self.model.best_iteration + 1
            if use_early_stopping
            else self.model.get_booster().num_boosted_rounds()
        )

        val_loss = (
            log_loss(y_val, self.predict(X_val), labels=[0, 1]) if has_val else None
        )

        return val_loss, int(best_iteration)

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]
