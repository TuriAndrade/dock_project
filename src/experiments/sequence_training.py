"""Independent supervised sequence training experiments."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from ..config import (
    PROJECT_ROOT,
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_DATA_FRACTION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
)
from ..data import SequenceDataset, get_h5_path
from ..models import SequenceModel
from ..trainers import (
    SequenceTrainer,
    SequenceTrainerConfig,
    save_loss_plots,
)
from ..utils import save_json, file_signature
from .utils import (
    load_dataset_split,
    seed_everything,
    preprocessing_metadata,
    prepare_run,
)


def load_sequence_split(
    data_seed=DEFAULT_SEED,
    data_dir=DATA_DIR,
    final=False,
    data_params=None,
    data_fraction=DEFAULT_DATA_FRACTION,
    subset_seed=DEFAULT_SEED,
) -> tuple[SequenceDataset, SequenceDataset]:
    train, evaluation = load_dataset_split(
        SequenceDataset,
        data_dir=data_dir,
        data_seed=data_seed,
        data_fraction=data_fraction,
        subset_seed=subset_seed,
        final=final,
        **(data_params or {}),
    )

    for dataset in (train, evaluation):
        if set(np.unique(dataset.targets)) != {0, 1}:
            raise ValueError("Each split must contain both classes.")

    return train, evaluation


@dataclass
class SequenceTraining:
    model_cls: type[SequenceModel]
    model_params: dict
    trainer_params: dict
    data_params: dict

    save_dir: Path

    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR
    data_fraction: float = DEFAULT_DATA_FRACTION
    subset_seed: int = DEFAULT_SEED

    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS

    def get_config(self, best_iteration=None, save_predictions=False) -> dict:
        final = best_iteration is not None

        trainer_params = {
            "verbose": False,
            **self.trainer_params,
        }

        if final:
            trainer_params.update(
                epochs=best_iteration,
                patience=0,
                warmup_epochs=min(
                    trainer_params.get("warmup_epochs", 0),
                    best_iteration,
                ),
            )

        return {
            "stage": "refit" if final else "tuning",
            "model": self.model_cls.__name__,
            "model_params": dict(self.model_params),
            "trainer_params": trainer_params,
            "data_params": dict(self.data_params),
            "seed": self.seed,
            "data_seed": self.data_seed,
            "data_dir": str((PROJECT_ROOT / self.data_dir).resolve()),
            "data_fraction": self.data_fraction,
            "subset_seed": self.subset_seed,
            "decision_time": DECISION_TIME,
            "dataset_signature": file_signature(
                get_h5_path(seed=self.data_seed, data_dir=self.data_dir)
            ),
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "save_predictions": save_predictions,
        }

    def _run(
        self,
        best_iteration=None,
        save_predictions=False,
        override=False,
    ) -> dict:
        final = best_iteration is not None
        save_dir = Path(self.save_dir).resolve()

        config = self.get_config(best_iteration, save_predictions)

        artifacts = ["losses.pdf"]

        if final:
            artifacts.extend(["checkpoint_last.pt", "plots.pdf"])

            if save_predictions:
                artifacts.append("predictions.npz")

        cached = prepare_run(save_dir, config, artifacts, override)

        if cached is not None:
            return cached

        seed_everything(self.seed)

        train, evaluation = load_sequence_split(
            data_seed=self.data_seed,
            data_dir=self.data_dir,
            data_fraction=self.data_fraction,
            subset_seed=self.subset_seed,
            data_params=self.data_params,
            final=final,
        )

        try:
            preprocessor = train.preprocessor

            model = self.model_cls(
                vocabulary_sizes=preprocessor.vocabulary_sizes,
                categorical_fields=preprocessor.categorical_fields,
                n_continuous=len(preprocessor.continuous_fields),
                **config["model_params"],
            )

            trainer = SequenceTrainer(
                SequenceTrainerConfig(
                    model=model,
                    **config["trainer_params"],
                )
            )

            loader_params = {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "seed": self.seed,
                "pin_memory": trainer.device.type == "cuda",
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

            if not final and (
                not isfinite(result["val_loss"])
                or not all(isfinite(v) for v in result["val_metrics"].values())
            ):
                raise ValueError("Nonfinite validation results.")

            losses_path = save_dir / "losses.pdf"

            save_loss_plots(
                result["history"],
                losses_path,
                title=self.model_cls.__name__,
            )

            metadata = {
                **config,
                "preprocessing": preprocessing_metadata(preprocessor),
                "n_train_samples": len(train),
            }

            results = {
                **metadata,
                **result,
                "losses_path": str(losses_path),
            }

            if final:
                checkpoint_path = save_dir / "checkpoint_last.pt"

                results.update(
                    trainer.eval(
                        eval_loader,
                        plots_path=save_dir / "plots.pdf",
                        predictions_path=(
                            save_dir / "predictions.npz" if save_predictions else None
                        ),
                    )
                )

                trainer.save(checkpoint_path, metadata=metadata)

                results.update(
                    checkpoint_path=str(checkpoint_path),
                    n_refit_samples=len(train),
                    n_test_samples=len(evaluation),
                )

            else:
                results["n_val_samples"] = len(evaluation)

            save_json(save_dir / "results.json", results)

            return results

        finally:
            train.close()
            evaluation.close()

    def run(self, override=False) -> dict:
        return self._run(override=override)

    def refit(
        self,
        best_iteration,
        save_predictions=False,
        override=False,
    ) -> dict:
        if type(best_iteration) is not int or best_iteration < 1:
            raise ValueError("best_iteration must be a positive integer.")

        return self._run(
            best_iteration=best_iteration,
            save_predictions=save_predictions,
            override=override,
        )
