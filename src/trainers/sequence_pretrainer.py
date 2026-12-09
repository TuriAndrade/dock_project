"""Single-device self-supervised sequence pretraining."""

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..models import SequenceModel
from .optimizer import AdamW


@dataclass
class SequencePretrainerConfig:
    encoder: SequenceModel
    projector: nn.Module
    objective: nn.Module

    device: str = "auto"
    precision: str = "fp32"

    epochs: int = 100

    lr: float = 3e-4
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    lr_schedule: str = "constant"
    wd_schedule: str = "constant"
    warmup_epochs: int = 0
    start_lr: float = 1e-6
    final_lr: float = 1e-6
    final_wd: float = 0.0

    grad_accum_steps: int = 1
    grad_clip: float | None = 1.0

    verbose: bool = False


class SequencePretrainer:
    def __init__(self, config: SequencePretrainerConfig):
        if config.epochs < 1 or config.grad_accum_steps < 1:
            raise ValueError("Invalid epochs or gradient accumulation.")

        if not 0 <= config.warmup_epochs <= config.epochs:
            raise ValueError("Invalid warmup duration.")

        if config.lr_schedule not in (
            "constant",
            "cosine",
        ) or config.wd_schedule not in ("constant", "cosine"):
            raise ValueError("Unknown schedule.")

        if config.warmup_epochs and config.lr_schedule != "cosine":
            raise ValueError("Warmup requires cosine LR scheduling.")

        if config.grad_clip is not None and not (
            isfinite(config.grad_clip) and config.grad_clip > 0
        ):
            raise ValueError("grad_clip must be finite and positive.")

        if config.precision not in ("fp32", "bf16"):
            raise ValueError("Unknown precision.")

        if not isinstance(config.encoder.head, nn.Identity):
            raise ValueError("Construct the encoder with output_dim=None.")

        if any(p.requires_grad for p in config.objective.parameters()):
            raise ValueError("The SSL objective must not have trainable parameters.")

        self.config = config

        device = config.device

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if config.precision == "bf16":
            if self.device.type != "cuda":
                raise ValueError("BF16 requires a CUDA device.")

            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("CUDA device does not support BF16.")

        self.encoder = config.encoder.to(self.device)
        self.projector = config.projector.to(self.device)
        self.objective = config.objective.to(self.device)

        self.parameters = [
            p
            for p in chain(
                self.encoder.parameters(),
                self.projector.parameters(),
            )
            if p.requires_grad
        ]

    def _autocast(self):
        return (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.config.precision == "bf16"
            else nullcontext()
        )

    def _epoch(
        self,
        loader,
        optimizer,
        lr_scheduler=None,
        wd_scheduler=None,
    ):
        self.encoder.train()
        self.projector.train()
        self.objective.train()

        cfg = self.config
        n_batches = len(loader)
        accumulating = cfg.grad_accum_steps > 1

        n_samples = steps = group_samples = 0
        totals = None

        optimizer.zero_grad(set_to_none=True)

        iterator = tqdm(
            loader,
            desc="Train",
            leave=False,
            disable=not cfg.verbose,
        )

        for i, batch in enumerate(iterator, 1):
            n = batch["sample_index"].numel()

            if n < 2:
                raise ValueError("SSL requires at least two entities per batch.")

            categorical = batch["categorical"].to(self.device, non_blocking=True)
            continuous = batch["continuous"].to(self.device, non_blocking=True)
            padding_mask = batch["padding_mask"].to(self.device, non_blocking=True)

            if categorical.size(0) != 2 * n:
                raise ValueError("Expected two aligned views per entity.")

            with self._autocast():
                h = self.encoder.encode(
                    categorical,
                    continuous,
                    padding_mask,
                )

                z = self.projector(h)

            z_a, z_b = z.float().chunk(2, dim=0)

            loss, metrics = self.objective(
                z_a,
                z_b,
                continuous=continuous,
                categorical=categorical,
                padding_mask=padding_mask,
            )

            with torch.no_grad():
                metrics = {
                    "loss": loss.detach(),
                    **metrics,
                    "encoder_mean_std": (
                        h.detach().float().reshape(2, n, -1).std(dim=1).mean()
                    ),
                }

                if totals is None:
                    names = tuple(metrics)
                    totals = torch.zeros(len(names), device=self.device)

                totals.add_(
                    torch.stack([metrics[name].float() for name in names]),
                    alpha=n,
                )

            (loss * n if accumulating else loss).backward()

            n_samples += n
            group_samples += n

            if i % cfg.grad_accum_steps == 0 or i == n_batches:
                if accumulating:
                    for p in self.parameters:
                        if p.grad is not None:
                            p.grad.div_(group_samples)

                if cfg.grad_clip is not None:
                    nn.utils.clip_grad_norm_(
                        self.parameters,
                        cfg.grad_clip,
                    )

                optimizer.step()

                if lr_scheduler is not None:
                    lr_scheduler.step()

                if wd_scheduler is not None:
                    wd_scheduler.step()

                optimizer.zero_grad(set_to_none=True)

                group_samples = 0
                steps += 1

        if not n_samples:
            raise ValueError("DataLoader produced no samples.")

        metrics = dict(zip(names, (totals / n_samples).cpu().tolist()))

        if not all(isfinite(v) for v in metrics.values()):
            raise ValueError("Nonfinite pretraining loss or metrics.")

        return {
            "loss": metrics.pop("loss"),
            "metrics": metrics,
            "n_samples": n_samples,
            "steps": steps,
        }

    def fit(self, train_loader: DataLoader, on_epoch_end=None) -> dict:
        cfg = self.config

        updates = (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps

        if not updates:
            raise ValueError("Training DataLoader is empty.")

        adamw = AdamW(
            models=[self.encoder, self.projector],
            betas=cfg.betas,
            eps=cfg.eps,
            ref_lr=cfg.lr,
            ref_wd=cfg.weight_decay,
            use_lr_scheduler=cfg.lr_schedule == "cosine",
            warmup_steps=cfg.warmup_epochs * updates,
            start_lr=cfg.start_lr,
            final_lr=cfg.final_lr,
            T_max=cfg.epochs * updates,
            use_wd_scheduler=cfg.wd_schedule == "cosine",
            final_wd=cfg.final_wd,
        )

        optimizer = adamw.get_optimizer()
        lr_scheduler = adamw.get_lr_scheduler()
        wd_scheduler = adamw.get_wd_scheduler()

        history = []

        for epoch in tqdm(
            range(1, cfg.epochs + 1),
            desc="Epochs",
            disable=not cfg.verbose,
        ):
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]

            train = self._epoch(
                train_loader,
                optimizer,
                lr_scheduler,
                wd_scheduler,
            )

            if train["steps"] != updates:
                raise RuntimeError(f"Expected {updates} updates, got {train['steps']}.")

            entry = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train["loss"],
                "train_metrics": train["metrics"],
                "n_samples": train["n_samples"],
                "steps": train["steps"],
                "epoch_seconds": perf_counter() - start,
            }

            history.append(entry)

            if on_epoch_end is not None:
                on_epoch_end(epoch)

            if cfg.verbose:
                tqdm.write(str(entry))

        self.encoder.eval()
        self.projector.eval()
        self.objective.eval()

        return {
            "epochs_trained": len(history),
            "train_loss": history[-1]["train_loss"],
            "train_metrics": history[-1]["train_metrics"],
            "history": history,
        }

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(path.suffix + ".tmp")

        torch.save(
            {
                "encoder_state_dict": {
                    k: v.detach().cpu() for k, v in self.encoder.state_dict().items()
                },
                "projector_state_dict": {
                    k: v.detach().cpu() for k, v in self.projector.state_dict().items()
                },
                "metadata": metadata,
            },
            temporary,
        )

        temporary.replace(path)
