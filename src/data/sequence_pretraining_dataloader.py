"""Paired subsequence sampling for self-supervised pretraining."""

import random

import numpy as np

from ..config import (
    H5_CACHE_SIZE_BYTES,
    PRETRAINING_SAMPLES_DATASET,
    PRETRAINING_VIEW_SIZE,
    MIN_PRETRAINING_VIEW_SIZE,
)
from .sequence_dataloader import (
    SequenceDataset,
    collate_sequences,
)


class SequencePretrainingDataset(SequenceDataset):
    def __init__(
        self,
        h5_path,
        preprocessor,
        view_size=PRETRAINING_VIEW_SIZE,
        min_view_size=MIN_PRETRAINING_VIEW_SIZE,
        cache_size_bytes=H5_CACHE_SIZE_BYTES,
        sample_indices=None,
    ):
        if (
            type(view_size) is not int
            or type(min_view_size) is not int
            or not 1 <= min_view_size <= view_size
        ):
            raise ValueError("Require integer sizes: 1 <= min_view_size <= view_size.")

        super().__init__(
            h5_path,
            preprocessor,
            sample_group=PRETRAINING_SAMPLES_DATASET,
            window_size=None,
            cache_size_bytes=cache_size_bytes,
            sample_indices=sample_indices,
        )

        self.view_size = view_size

        # Keep only entities with enough events for two disjoint views.
        valid = self.end_indices - self.start_indices >= 2 * min_view_size

        self.sample_indices = self.sample_indices[valid]
        self.start_indices = self.start_indices[valid]
        self.end_indices = self.end_indices[valid]
        self.cutoffs = self.cutoffs[valid]
        self.n_samples = len(self.sample_indices)

        if self.n_samples < 2:
            raise ValueError("Pretraining requires at least two eligible entities.")

        if len(np.unique(self.sample_indices)) != self.n_samples:
            raise ValueError("Pretraining samples must be unique.")

    def __getitem__(self, index):
        index = int(index)

        if not 0 <= index < len(self):
            raise IndexError(index)

        start = int(self.start_indices[index])
        n = int(self.end_indices[index]) - start
        cutoff = self.cutoffs[index]

        length = min(self.view_size, n // 2)

        # Uniformly sample two non-overlapping contiguous views.
        a, b = random.sample(range(n - 2 * length + 2), 2)

        if a < b:
            b += length - 1
        else:
            a += length - 1

        a, b = start + a, start + b

        return {
            "view_a": self._read_sequence(a, a + length, cutoff, start),
            "view_b": self._read_sequence(b, b + length, cutoff, start),
            "sample_index": int(self.sample_indices[index]),
        }

    def _get_collate_fn(self):
        return collate_pretraining


def collate_pretraining(batch):
    views = [
        {**sample[view], "sample_index": sample["sample_index"]}
        for view in ("view_a", "view_b")
        for sample in batch
    ]

    result = collate_sequences(views)
    result["sample_index"] = result["sample_index"][: len(batch)]

    return result
