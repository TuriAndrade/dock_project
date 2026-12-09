"""Evaluation plots for binary probabilistic classifiers."""

from pathlib import Path

import numpy as np

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from .metrics import compute_metrics


def plot_precision_recall(
    y: np.ndarray,
    predictions: np.ndarray,
    ax: Axes,
    ap: float,
) -> None:
    precision, recall, _ = precision_recall_curve(y, predictions)

    ax.step(recall, precision, where="post", label=f"AP = {ap:.4f}")

    ax.axhline(
        y.mean(),
        linestyle="--",
        color="gray",
        label=f"Prevalence = {y.mean():.4f}",
    )

    ax.set(
        title="Precision-Recall Curve",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1.05),
    )
    ax.legend()


def plot_roc(
    y: np.ndarray,
    predictions: np.ndarray,
    ax: Axes,
    auroc: float,
) -> None:
    fpr, tpr, _ = roc_curve(y, predictions)

    ax.plot(fpr, tpr, label=f"AUROC = {auroc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random")

    ax.set(
        title="ROC Curve",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1.05),
    )
    ax.legend()


def plot_calibration(
    y: np.ndarray,
    predictions: np.ndarray,
    ax: Axes,
    brier_score: float,
    log_loss: float,
) -> None:
    observed, predicted = calibration_curve(
        y,
        predictions,
        n_bins=10,
        strategy="quantile",
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        label=f"Brier = {brier_score:.4f}\nLog loss = {log_loss:.4f}",
    )

    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")

    ax.set(
        title="Calibration Curve",
        xlabel="Mean Predicted Probability",
        ylabel="Observed Positive Fraction",
        xlim=(0, 1),
        ylim=(0, 1.05),
    )
    ax.legend()


def plot_prediction_distribution(
    y: np.ndarray,
    predictions: np.ndarray,
    ax: Axes,
) -> None:
    bins = np.linspace(0, 1, 31)

    for label, name in ((0, "Negative"), (1, "Positive")):
        ax.hist(
            predictions[y == label],
            bins=bins,
            density=True,
            alpha=0.5,
            label=name,
        )

    ax.set(
        title="Prediction Distributions",
        xlabel="Predicted Probability",
        ylabel="Density",
        xlim=(0, 1),
    )
    ax.legend()


def save_evaluation_plots(
    y: np.ndarray,
    predictions: np.ndarray,
    path: str | Path,
    title: str | None = None,
    metrics: dict | None = None,
) -> None:
    if metrics is None:
        metrics = compute_metrics(y, predictions)

    fig = Figure(figsize=(11, 8), layout="constrained")
    axes = fig.subplots(2, 2)

    plot_precision_recall(y, predictions, axes[0, 0], metrics["ap"])
    plot_roc(y, predictions, axes[0, 1], metrics["auroc"])

    plot_calibration(
        y,
        predictions,
        axes[1, 0],
        metrics["brier_score"],
        metrics["log_loss"],
    )

    plot_prediction_distribution(y, predictions, axes[1, 1])

    for ax in axes.flat:
        ax.grid(alpha=0.2)

    if title is not None:
        fig.suptitle(title)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path)


def plot_losses(
    history: list[dict],
    ax: Axes,
) -> None:
    epochs = [entry["epoch"] for entry in history]
    train_losses = [entry["train_loss"] for entry in history]

    has_validation = all(entry.get("val_loss") is not None for entry in history)

    ax.plot(
        epochs,
        train_losses,
        label="Training loss",
    )

    if has_validation:
        ax.plot(
            epochs,
            [entry["val_loss"] for entry in history],
            label="Validation loss",
        )

    ax.set(
        title=("Training and Validation Loss" if has_validation else "Training Loss"),
        xlabel="Epoch",
        ylabel="Loss",
    )

    ax.grid(alpha=0.2)
    ax.legend()


def save_loss_plots(
    history: list[dict],
    path: str | Path,
    title: str | None = None,
) -> None:
    if not history:
        raise ValueError("Cannot plot an empty training history.")

    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()

    plot_losses(history, ax)

    if title is not None:
        fig.suptitle(title)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path)
