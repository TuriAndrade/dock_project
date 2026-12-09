"""Independent downstream adaptation of pretrained sequence encoders."""

import json
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch

from ..config import (
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
)
from ..data import get_h5_path
from ..models import SequenceModel, configure_adaptation
from ..trainers import SequenceTrainer, SequenceTrainerConfig
from .sequence_training import (
    seed_everything,
    load_sequence_split,
    build_sequence_model,
)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    temporary.replace(path)


def file_signature(path):
    path = Path(path).resolve()
    stat = path.stat()

    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def preprocessing_metadata(preprocessor):
    return {
        "categorical_fields": list(preprocessor.categorical_fields),
        "continuous_fields": list(preprocessor.continuous_fields),
        "time_scale": float(preprocessor.time_scale),
        "value_mean": float(preprocessor.value_mean),
        "value_std": float(preprocessor.value_std),
        "value_floor": float(preprocessor.value_floor),
        "vocabularies": {k: v.tolist() for k, v in preprocessor.vocabularies.items()},
    }


@dataclass
class PretrainedSequenceAdaptation:
    model_cls: type[SequenceModel]

    checkpoint_path: Path
    checkpoint_epoch: int

    adaptation_params: dict
    head_params: dict
    trainer_params: dict
    data_params: dict

    dropout: float | None = None

    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR

    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS

    cache_path: Path | None = None

    def get_config(self) -> dict:
        config = {
            "model": self.model_cls.__name__,
            "checkpoint_path": str(Path(self.checkpoint_path).resolve()),
            "checkpoint_epoch": self.checkpoint_epoch,
            "checkpoint_signature": file_signature(self.checkpoint_path),
            "dataset_signature": file_signature(
                get_h5_path(
                    seed=self.data_seed,
                    data_dir=self.data_dir,
                )
            ),
            "adaptation_params": self.adaptation_params,
            "head_params": self.head_params,
            "trainer_params": {
                **self.trainer_params,
                "verbose": False,
            },
            "data_params": self.data_params,
            "dropout": self.dropout,
            "seed": self.seed,
            "data_seed": self.data_seed,
            "data_dir": str(Path(self.data_dir).resolve()),
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
        }

        return json.loads(json.dumps(config, allow_nan=False))

    def load_cached(self) -> dict | None:
        if self.cache_path is None:
            return None

        path = Path(self.cache_path)

        if not path.is_file():
            return None

        try:
            result = json.loads(path.read_text(encoding="utf-8"))

            if (
                result["config"] == self.get_config()
                and result["best_iteration"] > 0
                and isfinite(result["val_loss"])
                and all(isfinite(v) for v in result["val_metrics"].values())
            ):
                return result

        except (ValueError, KeyError, TypeError, AttributeError):
            pass

        return None

    def _build_model(self, preprocessor):
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        metadata = checkpoint["metadata"]

        if metadata["model"] != self.model_cls.__name__:
            raise ValueError("Checkpoint architecture mismatch.")

        if metadata["data_seed"] != self.data_seed:
            raise ValueError("Checkpoint data seed mismatch.")

        if metadata["decision_time"] != DECISION_TIME:
            raise ValueError("Checkpoint decision time mismatch.")

        if metadata["epoch"] != self.checkpoint_epoch:
            raise ValueError("Checkpoint epoch mismatch.")

        saved_preprocessing = json.loads(json.dumps(metadata["preprocessing"]))

        if saved_preprocessing != preprocessing_metadata(preprocessor):
            raise ValueError("Checkpoint preprocessing mismatch.")

        model_params = deepcopy(metadata["model_params"])
        model_params["output_dim"] = None

        if self.dropout is not None and self.adaptation_params["method"] != "frozen":
            model_params["dropout"] = self.dropout
            model_params["embedding_params"]["dropout"] = self.dropout

        model = build_sequence_model(
            model_cls=self.model_cls,
            preprocessor=preprocessor,
            model_params=model_params,
        )

        model.load_state_dict(
            checkpoint["encoder_state_dict"],
            strict=True,
        )

        configure_adaptation(
            model,
            adaptation_params=self.adaptation_params,
            head_params=self.head_params,
        )

        return model, model_params, metadata

    def _run(self, save_dir=None, save_predictions=False) -> dict:
        final = save_dir is not None

        seed_everything(self.seed)

        train, evaluation, preprocessor = load_sequence_split(
            data_seed=self.data_seed,
            data_dir=self.data_dir,
            final=final,
            data_params=self.data_params,
        )

        try:
            model, model_params, metadata = self._build_model(preprocessor)

            n_parameters = sum(p.numel() for p in model.parameters())

            n_trainable_parameters = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )

            trainer = SequenceTrainer(
                SequenceTrainerConfig(
                    model=model,
                    **{
                        **self.trainer_params,
                        "verbose": False,
                    },
                )
            )

            loader_params = {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "seed": self.seed,
                "pin_memory": trainer.device.type == "cuda",
                "persistent_workers": self.num_workers > 0,
            }

            train_loader = train.get_dataloader(
                training=True,
                **loader_params,
            )

            eval_loader = evaluation.get_dataloader(
                training=False,
                **loader_params,
            )

            result = trainer.fit(
                train_loader,
                None if final else eval_loader,
            )

            output = {
                "config": self.get_config(),
                "model_params": model_params,
                "pretraining_objective": metadata["objective"],
                "pretraining_seed": metadata["seed"],
                "pretraining_model_params": metadata["model_params"],
                "pretraining_trainer_params": metadata["trainer_params"],
                "n_parameters": n_parameters,
                "n_trainable_parameters": n_trainable_parameters,
                "trainable_fraction": (n_trainable_parameters / n_parameters),
                "n_train_samples": len(train),
                **result,
            }

            if not final:
                if not isfinite(result["val_loss"]) or not all(
                    isfinite(v) for v in result["val_metrics"].values()
                ):
                    raise ValueError("Nonfinite validation results.")

                return {
                    **output,
                    "n_val_samples": len(evaluation),
                }

            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

            evaluation_result = trainer.eval(
                eval_loader,
                plots_path=save_dir / f"plots_seed_{self.seed}.pdf",
                predictions_path=(
                    save_dir / f"predictions_seed_{self.seed}.npz"
                    if save_predictions
                    else None
                ),
            )

            model_path = save_dir / f"model_seed_{self.seed}.pt"

            trainer.save(
                model_path,
                metadata={
                    **self.get_config(),
                    "model_params": model_params,
                    "pretraining_objective": metadata["objective"],
                    "pretraining_seed": metadata["seed"],
                    "preprocessing": preprocessing_metadata(preprocessor),
                    "n_parameters": n_parameters,
                    "n_trainable_parameters": n_trainable_parameters,
                },
            )

            return {
                **output,
                "seed": self.seed,
                "model_path": str(model_path),
                "n_refit_samples": len(train),
                **evaluation_result,
            }

        finally:
            train.close()
            evaluation.close()

    def run(self) -> dict:
        cached = self.load_cached()

        if cached is not None:
            return cached

        result = self._run()

        if self.cache_path is not None:
            save_json(self.cache_path, result)

        return result

    def refit(self, save_dir, save_predictions=False) -> dict:
        return self._run(
            save_dir=save_dir,
            save_predictions=save_predictions,
        )
