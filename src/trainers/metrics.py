import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    log_loss,
)


def compute_metrics(y: np.ndarray, predictions: np.ndarray) -> dict:
    return {
        "ap": float(average_precision_score(y, predictions)),
        "auroc": float(roc_auc_score(y, predictions)),
        "log_loss": float(log_loss(y, predictions, labels=[0, 1])),
    }
