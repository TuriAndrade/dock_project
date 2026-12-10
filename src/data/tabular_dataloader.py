from pathlib import Path

import numpy as np
import pandas as pd
from copy import copy

from ..config import (
    PROJECT_ROOT,
    DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_DATA_FRACTION,
    TABULAR_SAMPLES_DATASET,
)
from .generate_data import get_feature_columns
from .utils import subsample_indices


class TabularDataset:
    def __init__(
        self,
        data_dir=DATA_DIR,
        data_seed=DEFAULT_SEED,
        cutoffs=None,
        label_available_by=None,
        data_fraction=DEFAULT_DATA_FRACTION,
        subset_seed=DEFAULT_SEED,
    ):
        path = (
            PROJECT_ROOT
            / Path(data_dir)
            / f"seed_{data_seed}"
            / f"{TABULAR_SAMPLES_DATASET}.csv"
        )

        rows = pd.read_csv(path, float_precision="round_trip")

        if cutoffs is not None:
            rows = rows[rows.cutoff.isin(cutoffs)]

        if label_available_by is not None:
            rows = rows[rows.label_available_at <= label_available_by]

        indices = subsample_indices(
            np.arange(len(rows)),
            data_fraction=data_fraction,
            seed=subset_seed,
        )

        self.rows = rows.iloc[indices].reset_index(drop=True)
        self.feature_names = get_feature_columns()

        self.X = self.rows[self.feature_names].to_numpy()
        self.y = self.rows["target"].to_numpy()

    def __len__(self):
        return len(self.y)

    def get_data(self):
        return self.X, self.y

    def concat(self, other):
        if self.feature_names != other.feature_names:
            raise ValueError("Incompatible tabular datasets.")

        dataset = copy(self)

        dataset.rows = pd.concat(
            [self.rows, other.rows],
            ignore_index=True,
        )

        dataset.X = np.concatenate([self.X, other.X], axis=0)
        dataset.y = np.concatenate([self.y, other.y], axis=0)

        return dataset
