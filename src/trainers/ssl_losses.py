"""Self-supervised objectives for paired sequence representations."""

from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F
from ..config import CATEGORY_OFFSET


def _validate_pair(z_a, z_b):
    if z_a.ndim != 2 or z_a.shape != z_b.shape:
        raise ValueError("Expected two embeddings of equal shape (B, D).")

    if z_a.size(0) < 2 or z_a.size(1) < 1:
        raise ValueError("Expected at least two samples and one feature.")


class InfoNCELoss(nn.Module):
    """Symmetric InfoNCE with cross-view in-batch negatives."""

    def __init__(self, temperature: float = 0.1, *args, **kwargs):
        super().__init__()

        if not isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive.")

        self.temperature = temperature

    def forward(self, z_a, z_b, *args, **kwargs):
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
        *args,
        **kwargs,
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

    def forward(self, z_a, z_b, *args, **kwargs):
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


class BehaviorStatisticsLoss(nn.Module):
    """Symmetric cross-view prediction of behavioral statistics."""

    def __init__(
        self,
        preprocessor,
        rate_weight: float = 1.0,
        mean_weight: float = 1.0,
        variance_weight: float = 1.0,
        channel_weight: float = 1.0,
        mcc_weight: float = 1.0,
        eps: float = 1e-6,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.value_idx = preprocessor.continuous_fields.index("value")
        self.recency_idx = preprocessor.continuous_fields.index("recency")
        self.channel_idx = preprocessor.categorical_fields.index("channel")
        self.mcc_idx = preprocessor.categorical_fields.index("mcc")

        self.n_mcc = len(preprocessor.vocabularies["mcc"])
        self.output_dim = 4 + self.n_mcc

        self.channel_positive_id = CATEGORY_OFFSET + preprocessor.vocabularies[
            "channel"
        ].tolist().index(1)

        self.eps = eps

        self.weights = (
            rate_weight,
            mean_weight,
            variance_weight,
            channel_weight,
            mcc_weight,
        )

        if self.n_mcc < 1 or not isfinite(eps) or eps <= 0:
            raise ValueError("Invalid statistics configuration.")

        if not all(isfinite(w) and w >= 0 for w in self.weights) or not any(
            self.weights
        ):
            raise ValueError("Invalid loss weights.")

    @torch.no_grad()
    def _statistics(self, continuous, categorical, padding_mask):
        """Compute behavioral statistics for each unpadded subsequence."""

        valid = ~padding_mask
        n = valid.sum(dim=1)

        if (n < 2).any():
            raise ValueError("Each view must contain at least two events.")

        # Mean and variance of normalized log transaction values.
        values = continuous[..., self.value_idx].float()
        values = values.masked_fill(padding_mask, 0.0)

        mean = values.sum(dim=1) / n

        variance = (values - mean[:, None]).square().masked_fill(padding_mask, 0.0).sum(
            dim=1
        ) / n

        # Recover temporal distances from log1p-transformed recency.
        recency = torch.expm1(continuous[..., self.recency_idx].float())

        span = recency.masked_fill(padding_mask, -torch.inf).amax(
            dim=1
        ) - recency.masked_fill(padding_mask, torch.inf).amin(dim=1)

        log_rate = (n.float() - 1).log() - span.clamp_min(self.eps).log()

        # Proportion of transactions using channel 1.
        channel = (
            (categorical[..., self.channel_idx] == self.channel_positive_id) & valid
        ).sum(dim=1) / n

        # Empirical MCC probability distribution.
        mcc = categorical[..., self.mcc_idx] - CATEGORY_OFFSET
        mcc = mcc.masked_fill(padding_mask, 0)

        counts = torch.zeros(
            n.size(0),
            self.n_mcc,
            device=continuous.device,
            dtype=torch.float32,
        )

        counts.scatter_add_(1, mcc, valid.float())

        mcc_distribution = counts / n[:, None]

        return torch.cat(
            (
                torch.stack(
                    (log_rate, mean, variance, channel),
                    dim=1,
                ),
                mcc_distribution,
            ),
            dim=1,
        )

    def forward(self, z_a, z_b, continuous, categorical, padding_mask, *args, **kwargs):
        _validate_pair(z_a, z_b)

        if z_a.size(1) != self.output_dim or continuous.size(0) != 2 * z_a.size(0):
            raise ValueError("Invalid statistics prediction shape.")

        with torch.autocast(z_a.device.type, enabled=False):
            predictions = torch.cat((z_a, z_b), dim=0).float()

            targets = self._statistics(
                continuous,
                categorical,
                padding_mask,
            )

            # A predicts B, and B predicts A.
            targets = targets.roll(z_a.size(0), dims=0)

            losses = (
                F.mse_loss(predictions[:, 0], targets[:, 0]),
                F.mse_loss(predictions[:, 1], targets[:, 1]),
                F.mse_loss(predictions[:, 2], targets[:, 2]),
                F.binary_cross_entropy_with_logits(
                    predictions[:, 3],
                    targets[:, 3],
                ),
                F.kl_div(
                    F.log_softmax(predictions[:, 4:], dim=1),
                    targets[:, 4:],
                    reduction="batchmean",
                ),
            )

            loss = sum(w * v for w, v in zip(self.weights, losses))

        metrics = {
            name: value.detach()
            for name, value in zip(
                (
                    "rate_loss",
                    "mean_loss",
                    "variance_loss",
                    "channel_loss",
                    "mcc_loss",
                ),
                losses,
            )
        }

        return loss, metrics
