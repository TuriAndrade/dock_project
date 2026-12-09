"""Independent tabular training trials and temporal data splitting."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from ..config import (
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_NUM_WORKERS,
    SUPERVISED_SAMPLES_DATASET,
)
from ..data import get_feature_columns, load_tabular_data
from ..models import TabularModel
from ..models.pretrained_sequence_model_adapter import load_pretrained_encoder
from ..trainers import TabularTrainer, TabularTrainerConfig
from .sequence_training import load_sequence_split
from .utils import eligible_cutoffs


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
        shuffle=False,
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
    data_seed,
    data_dir,
    *,
    final=False,
    feature_mode="features",
    checkpoint_path=None,
    device="auto",
    batch_size=128,
    num_workers=DEFAULT_NUM_WORKERS,
    window_size=None,
):
    if feature_mode not in ("features", "embeddings", "both"):
        raise ValueError(f"Unknown feature mode: {feature_mode}")

    if feature_mode != "features" and checkpoint_path is None:
        raise ValueError("Embedding features require a pretrained checkpoint.")

    data = load_tabular_data(seed=data_seed, data_dir=data_dir)
    cutoffs = eligible_cutoffs()

    eligible = data[data.label_available_at <= DECISION_TIME]

    train = eligible[eligible.cutoff.isin(cutoffs if final else cutoffs[:-1])]

    evaluation = (
        data[data.cutoff == DECISION_TIME]
        if final
        else eligible[eligible.cutoff == cutoffs[-1]]
    )

    features = get_feature_columns()

    def arrays(rows):
        if set(rows.target.unique()) != {0, 1}:
            raise ValueError("Each split must contain both classes.")

        X = rows[features].to_numpy() if feature_mode != "embeddings" else None

        return X, rows.target.to_numpy()

    X, y = arrays(train)
    X_eval, y_eval = arrays(evaluation)

    if feature_mode == "features":
        return (X, y), (X_eval, y_eval)

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    train_sequences, eval_sequences, preprocessor = load_sequence_split(
        data_seed=data_seed,
        data_dir=data_dir,
        final=final,
        data_params={"window_size": window_size},
    )

    try:
        encoder, _, _ = load_pretrained_encoder(
            checkpoint_path,
            preprocessor,
            data_seed,
        )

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
            rows=train,
            **embedding_params,
        )

        Z_eval = extract_embeddings(
            dataset=eval_sequences,
            rows=evaluation,
            **embedding_params,
        )

    finally:
        train_sequences.close()
        eval_sequences.close()

    if feature_mode == "embeddings":
        return (Z, y), (Z_eval, y_eval)

    return (
        (np.concatenate([X, Z], axis=1), y),
        (np.concatenate([X_eval, Z_eval], axis=1), y_eval),
    )


@dataclass
class TabularTraining:
    model_cls: type[TabularModel]
    model_params: dict

    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR
    verbose: bool = False

    feature_mode: str = "features"
    checkpoint_path: Path | None = None

    device: str = "auto"
    batch_size: int = 128
    num_workers: int = DEFAULT_NUM_WORKERS
    window_size: int | None = None

    def run(self) -> dict:
        (X, y), (X_val, y_val) = load_tabular_split(
            self.data_seed,
            self.data_dir,
            feature_mode=self.feature_mode,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            window_size=self.window_size,
        )

        model = self.model_cls(
            seed=self.seed,
            **self.model_params,
        )

        trainer = TabularTrainer(
            TabularTrainerConfig(
                model=model,
                verbose=self.verbose,
            )
        )

        result = trainer.fit(X, y, X_val, y_val)

        if not all(isfinite(v) for v in result["val_metrics"].values()):
            raise ValueError("Nonfinite validation metrics.")

        feature_names = (
            list(get_feature_columns()) if self.feature_mode != "embeddings" else []
        )

        feature_names.extend(f"emb_{i}" for i in range(X.shape[1] - len(feature_names)))

        return {
            "model_params": dict(self.model_params),
            "feature_mode": self.feature_mode,
            "checkpoint_path": (
                str(Path(self.checkpoint_path).resolve())
                if self.feature_mode != "features"
                else None
            ),
            "window_size": self.window_size,
            "feature_names": feature_names,
            "n_features": X.shape[1],
            "seed": self.seed,
            "data_seed": self.data_seed,
            "n_train_samples": len(y),
            "n_val_samples": len(y_val),
            **result,
        }
