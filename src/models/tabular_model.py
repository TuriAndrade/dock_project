from abc import ABC, abstractmethod

import joblib
import numpy as np


class TabularModel(ABC):
    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> tuple[float | None, int | None]: ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def save(self, path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path) -> "TabularModel":
        model = joblib.load(path)

        if not isinstance(model, cls):
            raise TypeError(f"Expected a {cls.__name__} instance.")

        return model
