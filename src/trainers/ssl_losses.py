"""Self-supervised objectives for paired sequence representations."""

from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F


def _validate_pair(z_a, z_b):
    if z_a.ndim != 2 or z_a.shape != z_b.shape:
        raise ValueError("Expected two embeddings of equal shape (B, D).")

    if z_a.size(0) < 2 or z_a.size(1) < 1:
        raise ValueError("Expected at least two samples and one feature.")


class InfoNCELoss(nn.Module):
    """Symmetric InfoNCE with cross-view in-batch negatives."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()

        if not isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive.")

        self.temperature = temperature

    def forward(self, z_a, z_b):
        _validate_pair(z_a, z_b)

        with torch.autocast(z_a.device.type, enabled=False):
            z_a, z_b = z_a.float(), z_b.float()

            a = F.normalize(z_a, dim=-1)
            b = F.normalize(z_b, dim=-1)

            similarity = a @ b.T
            logits = similarity / self.temperature

            n = z_a.size(0)
            targets = torch.arange(n, device=z_a.device)

            loss = 0.5 * (
                F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)
            )

            with torch.no_grad():
                positive = similarity.diagonal()

                metrics = {
                    "positive_similarity": positive.mean(),
                    "negative_similarity": (similarity.sum() - positive.sum())
                    / (n * (n - 1)),
                    "retrieval_accuracy": 0.5
                    * (
                        (logits.argmax(dim=1) == targets).float().mean()
                        + (logits.argmax(dim=0) == targets).float().mean()
                    ),
                    "mean_std": 0.5 * (z_a.std(dim=0).mean() + z_b.std(dim=0).mean()),
                }

        return loss, metrics


class VICRegLoss(nn.Module):
    """Variance-invariance-covariance regularization."""

    def __init__(
        self,
        invariance_weight: float = 25.0,
        variance_weight: float = 25.0,
        covariance_weight: float = 1.0,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ):
        super().__init__()

        weights = (
            invariance_weight,
            variance_weight,
            covariance_weight,
        )

        if not all(isfinite(w) and w >= 0 for w in weights):
            raise ValueError("Loss weights must be finite and nonnegative.")

        if not all(isfinite(v) and v > 0 for v in (gamma, eps)):
            raise ValueError("Gamma and eps must be finite and positive.")

        self.invariance_weight = invariance_weight
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.gamma = gamma
        self.eps = eps

    def _statistics(self, z):
        n, dim = z.shape

        z = z - z.mean(dim=0)

        cov = z.T @ z / (n - 1)

        std = torch.sqrt(cov.diagonal() + self.eps)

        variance_loss = F.relu(self.gamma - std).mean()

        off_diag = cov - torch.diag_embed(cov.diagonal())

        covariance_loss = off_diag.square().sum() / dim

        return variance_loss, covariance_loss, std.mean()

    def forward(self, z_a, z_b):
        _validate_pair(z_a, z_b)

        with torch.autocast(z_a.device.type, enabled=False):
            z_a, z_b = z_a.float(), z_b.float()

            invariance = F.mse_loss(z_a, z_b)

            var_a, cov_a, std_a = self._statistics(z_a)
            var_b, cov_b, std_b = self._statistics(z_b)

            variance = 0.5 * (var_a + var_b)
            covariance = cov_a + cov_b

            loss = (
                self.invariance_weight * invariance
                + self.variance_weight * variance
                + self.covariance_weight * covariance
            )

            with torch.no_grad():
                metrics = {
                    "invariance_loss": invariance.detach(),
                    "variance_loss": variance.detach(),
                    "covariance_loss": covariance.detach(),
                    "mean_std": 0.5 * (std_a + std_b),
                    "positive_similarity": F.cosine_similarity(z_a, z_b, dim=-1).mean(),
                }

        return loss, metrics
