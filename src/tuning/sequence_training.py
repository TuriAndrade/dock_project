"""Independent sequence training trials and temporal data splitting."""

import random
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import h5py
import numpy as np
import torch

from ..config import (
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    SUPERVISED_SAMPLES_DATASET,
)
from ..data.sequence_dataloader import (
    get_h5_path,
    EventPreprocessor,
    SequenceDataset,
)
from ..models import SequenceModel
from ..models.sequence_embedder import SequenceEmbedder
from ..trainers import SequenceTrainer, SequenceTrainerConfig
from .utils import eligible_cutoffs


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_sequence_split(
    data_seed=DEFAULT_SEED,
    data_dir=DATA_DIR,
    final=False,
    data_params=None,
) -> tuple[SequenceDataset, SequenceDataset, EventPreprocessor]:
    data_params = {} if data_params is None else dict(data_params)

    h5_path = get_h5_path(seed=data_seed, data_dir=data_dir)
    preprocessor = EventPreprocessor().load(h5_path)

    with h5py.File(h5_path, "r") as h5:
        group = h5[SUPERVISED_SAMPLES_DATASET]

        cutoffs = group["cutoff"][:]
        label_available_at = group["label_available_at"][:]
        targets = group["target"][:]

    mature_cutoffs = eligible_cutoffs()
    eligible = label_available_at <= DECISION_TIME

    train_indices = np.flatnonzero(
        eligible
        & np.isin(
            cutoffs,
            mature_cutoffs if final else mature_cutoffs[:-1],
        )
    )

    eval_indices = np.flatnonzero(
        (cutoffs == DECISION_TIME)
        if final
        else eligible & (cutoffs == mature_cutoffs[-1])
    )

    for indices in (train_indices, eval_indices):
        if set(np.unique(targets[indices])) != {0, 1}:
            raise ValueError("Each split must contain both classes.")

    train_dataset = SequenceDataset(
        h5_path,
        preprocessor,
        sample_group=SUPERVISED_SAMPLES_DATASET,
        sample_indices=train_indices,
        **data_params,
    )

    eval_dataset = SequenceDataset(
        h5_path,
        preprocessor,
        sample_group=SUPERVISED_SAMPLES_DATASET,
        sample_indices=eval_indices,
        **data_params,
    )

    return train_dataset, eval_dataset, preprocessor


def build_sequence_model(
    model_cls: type[SequenceModel],
    preprocessor: EventPreprocessor,
    model_params: dict,
) -> SequenceModel:
    params = dict(model_params)
    embedding_params = params.pop("embedding_params")

    sequence_embedder = SequenceEmbedder(
        vocabulary_sizes=preprocessor.vocabulary_sizes,
        categorical_fields=preprocessor.categorical_fields,
        n_continuous=len(preprocessor.continuous_fields),
        **embedding_params,
    )

    return model_cls(
        sequence_embedder=sequence_embedder,
        **params,
    )


@dataclass
class SequenceTraining:
    model_cls: type[SequenceModel]
    model_params: dict
    trainer_params: dict
    data_params: dict

    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR

    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS

    verbose: bool = False

    def run(self) -> dict:
        seed_everything(self.seed)

        train_dataset, val_dataset, preprocessor = load_sequence_split(
            data_seed=self.data_seed,
            data_dir=self.data_dir,
            data_params=self.data_params,
        )

        try:
            model = build_sequence_model(
                model_cls=self.model_cls,
                preprocessor=preprocessor,
                model_params=self.model_params,
            )

            trainer_params = dict(self.trainer_params)
            trainer_params.setdefault("verbose", self.verbose)

            trainer = SequenceTrainer(
                SequenceTrainerConfig(
                    model=model,
                    **trainer_params,
                )
            )

            loader_params = {
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "seed": self.seed,
                "pin_memory": trainer.device.type == "cuda",
            }

            train_loader = train_dataset.get_dataloader(
                training=True,
                **loader_params,
            )

            val_loader = val_dataset.get_dataloader(
                training=False,
                **loader_params,
            )

            result = trainer.fit(train_loader, val_loader)

            if not isfinite(result["val_loss"]) or not all(
                isfinite(v) for v in result["val_metrics"].values()
            ):
                raise ValueError("Nonfinite validation results.")

            return {
                "model_params": dict(self.model_params),
                "trainer_params": dict(self.trainer_params),
                "data_params": dict(self.data_params),
                "seed": self.seed,
                "data_seed": self.data_seed,
                "batch_size": self.batch_size,
                "num_workers": self.num_workers,
                "n_train_samples": len(train_dataset),
                "n_val_samples": len(val_dataset),
                **result,
            }

        finally:
            train_dataset.close()
            val_dataset.close()
