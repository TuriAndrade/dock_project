"""Independent supervised tabular training experiments."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from ..config import (
    PROJECT_ROOT,
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_DATA_FRACTION,
    DEFAULT_NUM_WORKERS,
    TABULAR_SAMPLES_DATASET,
    SUPERVISED_SAMPLES_DATASET,
)
from ..data import TabularDataset, get_h5_path
from ..models import TabularModel, load_pretrained_encoder
from ..trainers import TabularTrainer, TabularTrainerConfig
from ..utils import save_json, file_signature
from .sequence_training import load_sequence_split
from .utils import (
    load_dataset_split,
    seed_everything,
    preprocessing_metadata,
    prepare_run,
)


@torch.inference_mode()
def extract_embeddings(
    model,
    dataset,
    rows,
    device,
    batch_size=128,
    num_workers=DEFAULT_NUM_WORKERS,
):
    """Extract embeddings and align them with tabular samples."""
    loader = dataset.get_dataloader(
        batch_size=batch_size,
        num_workers=num_workers,
        training=False,
        pin_memory=device.type == "cuda",
    )

    embeddings = []
    indices = []

    for batch in loader:
        z = model.encode(
            batch["categorical"].to(device, non_blocking=True),
            batch["continuous"].to(device, non_blocking=True),
            batch["padding_mask"].to(device, non_blocking=True),
        )

        embeddings.append(z.float().cpu().numpy())
        indices.append(batch["sample_index"].cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0)
    indices = np.concatenate(indices)

    with h5py.File(dataset.h5_path, "r") as h5:
        samples = h5[SUPERVISED_SAMPLES_DATASET]

        entity_ids = samples["entity_id"][:][indices]
        cutoffs = samples["cutoff"][:][indices]
        targets = samples["target"][:][indices]

    sequence_keys = pd.MultiIndex.from_arrays([entity_ids, cutoffs])
    tabular_keys = pd.MultiIndex.from_frame(rows[["entity_id", "cutoff"]])

    if (
        not sequence_keys.is_unique
        or not tabular_keys.is_unique
        or len(sequence_keys) != len(tabular_keys)
    ):
        raise ValueError("Inconsistent sequence and tabular samples.")

    order = sequence_keys.get_indexer(tabular_keys)

    if np.any(order < 0):
        raise ValueError("Missing sequence embeddings.")

    if not np.array_equal(targets[order], rows.target.to_numpy()):
        raise ValueError("Sequence and tabular targets do not match.")

    embeddings = embeddings[order]

    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite sequence embeddings.")

    return embeddings


def load_tabular_split(
    data_seed=DEFAULT_SEED,
    data_dir=DATA_DIR,
    *,
    final=False,
    data_fraction=DEFAULT_DATA_FRACTION,
    subset_seed=DEFAULT_SEED,
    data_params=None,
    feature_mode="features",
    checkpoint_path=None,
    device="auto",
    batch_size=128,
    num_workers=DEFAULT_NUM_WORKERS,
):
    if feature_mode not in ("features", "embeddings", "features_and_embeddings"):
        raise ValueError(f"Unknown feature mode: {feature_mode}")

    if feature_mode != "features" and checkpoint_path is None:
        raise ValueError("Embedding features require a pretrained checkpoint.")

    split_params = {
        "data_seed": data_seed,
        "data_dir": data_dir,
        "data_fraction": data_fraction,
        "subset_seed": subset_seed,
        "final": final,
    }

    train, evaluation = load_dataset_split(
        TabularDataset,
        **split_params,
    )

    X, y = train.get_data()
    X_eval, y_eval = evaluation.get_data()

    for targets in (y, y_eval):
        if set(np.unique(targets)) != {0, 1}:
            raise ValueError("Each split must contain both classes.")

    feature_names = list(train.feature_names)

    if feature_mode == "features":
        return (X, y), (X_eval, y_eval), feature_names

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    train_sequences, eval_sequences = load_sequence_split(
        **split_params,
        data_params=data_params,
    )

    try:
        encoder, _, metadata = load_pretrained_encoder(
            checkpoint_path=checkpoint_path,
            data_seed=data_seed,
        )

        if metadata["preprocessing"] != preprocessing_metadata(
            train_sequences.preprocessor
        ):
            raise ValueError("Checkpoint preprocessing mismatch.")

        encoder.requires_grad_(False)
        encoder.to(device)
        encoder.eval()

        embedding_params = {
            "model": encoder,
            "device": device,
            "batch_size": batch_size,
            "num_workers": num_workers,
        }

        Z = extract_embeddings(
            dataset=train_sequences,
            rows=train.rows,
            **embedding_params,
        )

        Z_eval = extract_embeddings(
            dataset=eval_sequences,
            rows=evaluation.rows,
            **embedding_params,
        )

    finally:
        train_sequences.close()
        eval_sequences.close()

    embedding_names = [f"emb_{i}" for i in range(Z.shape[1])]

    if feature_mode == "embeddings":
        return (Z, y), (Z_eval, y_eval), embedding_names

    return (
        (np.concatenate([X, Z], axis=1), y),
        (np.concatenate([X_eval, Z_eval], axis=1), y_eval),
        feature_names + embedding_names,
    )


@dataclass
class TabularTraining:
    model_cls: type[TabularModel]
    model_params: dict

    save_dir: Path

    trainer_params: dict = field(default_factory=dict)
    data_params: dict = field(default_factory=dict)

    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR
    data_fraction: float = DEFAULT_DATA_FRACTION
    subset_seed: int = DEFAULT_SEED

    feature_mode: str = "features"
    checkpoint_path: Path | None = None

    device: str = "auto"
    batch_size: int = 128
    num_workers: int = DEFAULT_NUM_WORKERS

    def get_config(self, best_iteration=None, save_predictions=False) -> dict:
        final = best_iteration is not None

        model_params = dict(self.model_params)

        if final:
            model_params.update(
                n_estimators=best_iteration,
                early_stopping_rounds=0,
            )

        data_dir = (PROJECT_ROOT / self.data_dir).resolve()

        csv_path = (
            data_dir / f"seed_{self.data_seed}" / f"{TABULAR_SAMPLES_DATASET}.csv"
        )

        config = {
            "stage": "refit" if final else "tuning",
            "model": self.model_cls.__name__,
            "model_params": model_params,
            "trainer_params": {
                "verbose": False,
                **self.trainer_params,
            },
            "data_params": dict(self.data_params),
            "seed": self.seed,
            "data_seed": self.data_seed,
            "data_dir": str(data_dir),
            "data_fraction": self.data_fraction,
            "subset_seed": self.subset_seed,
            "decision_time": DECISION_TIME,
            "dataset_signature": file_signature(csv_path),
            "feature_mode": self.feature_mode,
            "device": self.device,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "save_predictions": save_predictions,
        }

        if self.feature_mode != "features":
            if self.checkpoint_path is None:
                raise ValueError("Embedding features require a pretrained checkpoint.")

            config.update(
                pretrained_checkpoint_path=str(Path(self.checkpoint_path).resolve()),
                checkpoint_signature=file_signature(self.checkpoint_path),
                sequence_dataset_signature=file_signature(
                    get_h5_path(
                        seed=self.data_seed,
                        data_dir=self.data_dir,
                    )
                ),
            )

        return config

    def _run(
        self,
        best_iteration=None,
        save_predictions=False,
        override=False,
    ) -> dict:
        final = best_iteration is not None
        save_dir = Path(self.save_dir).resolve()

        config = self.get_config(best_iteration, save_predictions)

        artifacts = []

        if final:
            artifacts.extend(["checkpoint_last.joblib", "plots.pdf"])

            if save_predictions:
                artifacts.append("predictions.npz")

        cached = prepare_run(save_dir, config, artifacts, override)

        if cached is not None:
            return cached

        seed_everything(self.seed)

        (X, y), (X_eval, y_eval), feature_names = load_tabular_split(
            data_seed=self.data_seed,
            data_dir=self.data_dir,
            data_fraction=self.data_fraction,
            subset_seed=self.subset_seed,
            data_params=self.data_params,
            feature_mode=self.feature_mode,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            final=final,
        )

        model = self.model_cls(
            seed=self.seed,
            **config["model_params"],
        )

        trainer = TabularTrainer(
            TabularTrainerConfig(
                model=model,
                **config["trainer_params"],
            )
        )

        result = trainer.fit(
            X,
            y,
            None if final else X_eval,
            None if final else y_eval,
        )

        if not final and (
            not isfinite(result["val_loss"])
            or not all(isfinite(v) for v in result["val_metrics"].values())
        ):
            raise ValueError("Nonfinite validation results.")

        results = {
            **config,
            **result,
            "feature_names": feature_names,
            "n_features": X.shape[1],
            "n_train_samples": len(y),
        }

        if final:
            checkpoint_path = save_dir / "checkpoint_last.joblib"

            results.update(
                trainer.eval(
                    X_eval,
                    y_eval,
                    plots_path=save_dir / "plots.pdf",
                    predictions_path=(
                        save_dir / "predictions.npz" if save_predictions else None
                    ),
                )
            )

            trainer.save(checkpoint_path)

            results.update(
                checkpoint_path=str(checkpoint_path),
                n_refit_samples=len(y),
                n_test_samples=len(y_eval),
            )

        else:
            results["n_val_samples"] = len(y_eval)

        save_json(save_dir / "results.json", results)

        return results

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
