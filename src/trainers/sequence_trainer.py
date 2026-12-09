"""Single-device training for binary sequence classifiers."""

from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torch.nn.utils import parametrize

from ..models import SequenceModel
from .metrics import compute_metrics
from .optimizer import AdamW


@dataclass
class SequenceTrainerConfig:
    model: SequenceModel
    device: str = "auto"
    precision: str = "fp32"
    epochs: int = 100
    patience: int = 10
    min_delta: float = 0.0
    lr: float = 1e-3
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
    verbose: bool = True


class SequenceTrainer:
    def __init__(self, config: SequenceTrainerConfig):
        if config.epochs < 1 or config.grad_accum_steps < 1 or config.patience < 0:
            raise ValueError("Invalid epochs, accumulation or patience.")

        if not 0 <= config.warmup_epochs <= config.epochs:
            raise ValueError("Invalid warmup duration.")

        if config.lr_schedule not in (
            "constant",
            "cosine",
        ) or config.wd_schedule not in ("constant", "cosine"):
            raise ValueError("Unknown schedule.")

        if config.warmup_epochs and config.lr_schedule != "cosine":
            raise ValueError("Warmup requires cosine LR scheduling.")

        values = (
            config.lr,
            config.weight_decay,
            config.min_delta,
            config.start_lr,
            config.final_lr,
            config.final_wd,
            config.eps,
        )

        if (
            not all(isfinite(v) and v >= 0 for v in values)
            or config.lr == 0
            or config.eps == 0
        ):
            raise ValueError("Invalid optimization parameters.")

        if len(config.betas) != 2 or not all(0 <= beta < 1 for beta in config.betas):
            raise ValueError("Invalid AdamW betas.")

        if config.grad_clip is not None and not (
            isfinite(config.grad_clip) and config.grad_clip > 0
        ):
            raise ValueError("grad_clip must be positive.")

        if config.precision not in ("fp32", "bf16"):
            raise ValueError("Unknown precision.")

        self.config = config

        device = config.device

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if config.precision == "bf16":
            if self.device.type != "cuda":
                raise ValueError("BF16 requires a CUDA device in this trainer.")

            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("CUDA device does not support BF16.")

        self.model = config.model.to(self.device)
        self.loss_fn = nn.BCEWithLogitsLoss()

        head_params = {id(p) for p in self.model.head.parameters()}

        self.encoder_frozen = not any(
            p.requires_grad for p in self.model.parameters() if id(p) not in head_params
        )

    def _autocast(self):
        return (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.config.precision == "bf16"
            else nullcontext()
        )

    def _epoch(
        self,
        loader,
        optimizer=None,
        lr_scheduler=None,
        wd_scheduler=None,
        collect_predictions=False,
    ):
        training = optimizer is not None

        self.model.train(training)

        if training and self.encoder_frozen:
            self.model.eval()
            self.model.head.train()

        cfg = self.config
        n_batches = len(loader)
        accumulating = cfg.grad_accum_steps > 1

        total_loss = torch.zeros(
            (),
            device=self.device,
            dtype=torch.float64,
        )

        n_samples = steps = group_samples = 0
        y_true, y_pred, indices = [], [], []

        if training:
            optimizer.zero_grad(set_to_none=True)

        iterator = tqdm(
            loader,
            desc="Train" if training else "Evaluation",
            leave=False,
            disable=not cfg.verbose,
        )

        with torch.enable_grad() if training else torch.inference_mode():
            for i, batch in enumerate(iterator, 1):
                categorical = batch["categorical"].to(self.device, non_blocking=True)
                continuous = batch["continuous"].to(self.device, non_blocking=True)
                padding_mask = batch["padding_mask"].to(self.device, non_blocking=True)
                target = batch["target"].to(self.device, non_blocking=True)

                n = target.numel()

                if not n:
                    raise ValueError("Empty batch.")

                with self._autocast(), parametrize.cached():
                    logits = (
                        self.model(
                            categorical,
                            continuous,
                            padding_mask,
                        )
                        .squeeze(-1)
                        .float()
                    )

                loss = self.loss_fn(logits, target)

                total_loss += loss.detach().double() * n
                n_samples += n

                if collect_predictions:
                    y_true.append(batch["target"])
                    y_pred.append(logits.detach().sigmoid())
                    indices.append(batch["sample_index"])

                if training:
                    (loss * n if accumulating else loss).backward()
                    group_samples += n

                    if i % cfg.grad_accum_steps == 0 or i == n_batches:
                        if accumulating:
                            for parameter in self.model.parameters():
                                if parameter.grad is not None:
                                    parameter.grad.div_(group_samples)

                        if cfg.grad_clip is not None:
                            nn.utils.clip_grad_norm_(
                                self.model.parameters(),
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

        result = {
            "loss": total_loss.item() / n_samples,
            "n_samples": n_samples,
            "steps": steps,
        }

        if not isfinite(result["loss"]):
            raise ValueError("Nonfinite epoch loss.")

        if collect_predictions:
            result.update(
                y_true=torch.cat(y_true).cpu().numpy(),
                y_pred=torch.cat(y_pred).cpu().numpy(),
                sample_index=torch.cat(indices).cpu().numpy(),
            )

        return result

    def _save_best(self):
        return {
            key: value.detach().cpu().clone()
            for key, value in self.model.state_dict().items()
        }

    def _restore_best(self, state):
        self.model.load_state_dict(state)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> dict:
        cfg = self.config

        updates = (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps

        if not updates:
            raise ValueError("Training DataLoader is empty.")

        adamw = AdamW(
            models=self.model,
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

        best_loss, best_iteration, stale = float("inf"), 0, 0
        best_state = best_metrics = None
        history = []

        for epoch in tqdm(
            range(1, cfg.epochs + 1),
            desc="Epochs",
            disable=not cfg.verbose,
        ):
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
                "train_loss": train["loss"],
                "lr": lr,
            }

            if val_loader is not None:
                val = self._epoch(
                    val_loader,
                    collect_predictions=True,
                )

                metrics = compute_metrics(
                    val["y_true"],
                    val["y_pred"],
                )

                loss = val["loss"]

                entry.update(
                    val_loss=loss,
                    val_metrics=metrics,
                )

                if loss < best_loss - cfg.min_delta:
                    best_loss, best_iteration, stale = loss, epoch, 0
                    best_state = self._save_best()
                    best_metrics = metrics
                else:
                    stale += 1

            history.append(entry)

            if cfg.verbose:
                tqdm.write(str(entry))

            if val_loader is not None and cfg.patience and stale >= cfg.patience:
                break

        if best_state is not None:
            self._restore_best(best_state)

        self.model.eval()

        result = {
            "val_loss": best_loss if val_loader is not None else None,
            "best_iteration": (
                best_iteration if val_loader is not None else len(history)
            ),
            "epochs_trained": len(history),
            "history": history,
        }

        if val_loader is not None:
            result["val_metrics"] = best_metrics

        return result

    def eval(
        self,
        loader: DataLoader,
        plots_path=None,
        predictions_path=None,
    ) -> dict:
        output = self._epoch(
            loader,
            collect_predictions=True,
        )

        y = output["y_true"]
        predictions = output["y_pred"]

        metrics = compute_metrics(y, predictions)

        result = {
            "metrics": metrics,
            "n_samples": output["n_samples"],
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
            path = Path(predictions_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            with path.open("wb") as file:
                np.savez_compressed(
                    file,
                    y_true=y,
                    y_pred=predictions,
                    sample_index=output["sample_index"],
                )

            result["predictions_path"] = str(path)

        return result

    def save(self, path, metadata=None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "state_dict": self._save_best(),
                "metadata": metadata,
            },
            path,
        )
