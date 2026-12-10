import json
from pathlib import Path

import h5py
import numpy as np
import torch
from copy import copy
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler

from ..config import (
    PROJECT_ROOT,
    DATA_DIR,
    H5_FILENAME,
    EVENTS_DATASET,
    PREPROCESSING_DATASET,
    SUPERVISED_SAMPLES_DATASET,
    CATEGORICAL_FIELDS,
    CONTINUOUS_FIELDS,
    CATEGORY_OFFSET,
    PAD_ID,
    UNK_ID,
    TIME_SCALE,
    DECISION_TIME,
    SEQUENCE_WINDOW_SIZE,
    H5_CACHE_SIZE_BYTES,
    DEFAULT_SEED,
    DEFAULT_DATA_FRACTION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_PIN_MEMORY,
    DEFAULT_PERSISTENT_WORKERS,
    DEFAULT_PREFETCH_FACTOR,
    DEFAULT_MULTIPROCESSING_CONTEXT,
)
from .utils import subsample_indices


def get_h5_path(seed=DEFAULT_SEED, data_dir=DATA_DIR) -> Path:
    return PROJECT_ROOT / Path(data_dir) / f"seed_{seed}" / H5_FILENAME


class EventPreprocessor:
    def __init__(
        self,
        categorical_fields=CATEGORICAL_FIELDS,
        continuous_fields=CONTINUOUS_FIELDS,
        time_scale=TIME_SCALE,
    ):
        if time_scale <= 0:
            raise ValueError("time_scale must be positive.")

        self.categorical_fields = tuple(categorical_fields)
        self.continuous_fields = tuple(continuous_fields)
        self.time_scale = time_scale

        self.value_mean = self.value_std = self.value_floor = None
        self.vocabularies = {}

        if set(self.continuous_fields) - {
            "value",
            "delta_time",
            "recency",
            "absolute_time",
        }:
            raise ValueError("Unsupported continuous field.")

    def load(self, h5_path):
        """Load fitted statistics without scanning transactions."""
        with h5py.File(h5_path, "r") as h5:
            group = h5[PREPROCESSING_DATASET]

            stats = {
                key: json.loads(value)
                for key, value in zip(
                    group["key"].asstr()[:],
                    group["value"].asstr()[:],
                )
            }

        if stats["fit_cutoff"] != DECISION_TIME:
            raise ValueError("Preprocessing cutoff does not match DECISION_TIME.")

        self.value_mean = stats["value_mean"]
        self.value_std = stats["value_std"]
        self.value_floor = stats["value_floor"]

        self.vocabularies = {
            field: np.asarray(stats[f"{field}_vocabulary"], dtype=np.int64)
            for field in self.categorical_fields
        }

        return self

    @property
    def vocabulary_sizes(self):
        return {
            field: len(vocab) + CATEGORY_OFFSET
            for field, vocab in self.vocabularies.items()
        }

    def transform(
        self,
        timestamps,
        values,
        categories,
        cutoff,
        previous_timestamp=None,
    ):
        if self.value_mean is None:
            raise RuntimeError("Load the preprocessor first.")

        previous = timestamps[0] if previous_timestamp is None else previous_timestamp

        continuous = np.empty(
            (len(timestamps), len(self.continuous_fields)),
            dtype=np.float32,
        )

        for i, field in enumerate(self.continuous_fields):
            if field == "value":
                continuous[:, i] = (
                    np.log(np.maximum(values, self.value_floor)) - self.value_mean
                ) / self.value_std

            elif field == "delta_time":
                continuous[:, i] = np.log1p(np.diff(timestamps, prepend=previous))

            elif field == "recency":
                continuous[:, i] = np.log1p(cutoff - timestamps)

            elif field == "absolute_time":
                continuous[:, i] = timestamps / self.time_scale

        categorical = np.full(
            (len(timestamps), len(self.categorical_fields)),
            UNK_ID,
            dtype=np.int64,
        )

        for i, field in enumerate(self.categorical_fields):
            vocab = self.vocabularies[field]
            raw = categories[field]

            if len(vocab):
                indices = np.searchsorted(vocab, raw)

                valid = (indices < len(vocab)) & (
                    vocab[np.minimum(indices, len(vocab) - 1)] == raw
                )

                categorical[valid, i] = indices[valid] + CATEGORY_OFFSET

        return torch.from_numpy(continuous), torch.from_numpy(categorical)


class DistributedEvalSampler(Sampler[int]):
    """Shard evaluation samples without duplication."""

    def __init__(self, dataset, rank, world_size):
        self.indices = range(rank, len(dataset), world_size)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class SequenceDataset(Dataset):
    sample_group = SUPERVISED_SAMPLES_DATASET

    def __init__(
        self,
        data_dir=DATA_DIR,
        data_seed=DEFAULT_SEED,
        cutoffs=None,
        label_available_by=None,
        data_fraction=DEFAULT_DATA_FRACTION,
        subset_seed=DEFAULT_SEED,
        window_size=SEQUENCE_WINDOW_SIZE,
        cache_size_bytes=H5_CACHE_SIZE_BYTES,
    ):
        if window_size is not None and (
            type(window_size) is not int or window_size <= 0
        ):
            raise ValueError("window_size must be a positive integer or None.")

        self.h5_path = get_h5_path(seed=data_seed, data_dir=data_dir).resolve()
        self.preprocessor = EventPreprocessor().load(self.h5_path)
        self.window_size = window_size
        self.cache_size_bytes = cache_size_bytes

        self._h5 = self._events = None

        with h5py.File(self.h5_path, "r") as h5:
            group = h5[self.sample_group]
            sample_cutoffs = group["cutoff"][:]
            valid = np.ones(len(sample_cutoffs), dtype=bool)

            if cutoffs is not None:
                valid &= np.isin(sample_cutoffs, cutoffs)

            if label_available_by is not None:
                valid &= group["label_available_at"][:] <= label_available_by

            self.sample_indices = subsample_indices(
                np.flatnonzero(valid),
                data_fraction=data_fraction,
                seed=subset_seed,
            )

            selection = self.sample_indices

            self.start_indices = group["start_index"][:][selection]
            self.end_indices = group["end_index"][:][selection]
            self.cutoffs = sample_cutoffs[selection]

            self.targets = (
                group["target"][:][selection]
                if self.sample_group == SUPERVISED_SAMPLES_DATASET
                else None
            )

        self.n_samples = len(self.sample_indices)

    def _open_h5_if_needed(self):
        if self._h5 is None:
            self._h5 = h5py.File(
                self.h5_path,
                "r",
                rdcc_nbytes=self.cache_size_bytes,
            )

            group = self._h5[EVENTS_DATASET]

            fields = ("timestamp", *self.preprocessor.categorical_fields)

            if "value" in self.preprocessor.continuous_fields:
                fields = (*fields, "value")

            self._events = {field: group[field] for field in fields}

    def close(self):
        if getattr(self, "_h5", None) is not None:
            self._h5.close()

        self._h5 = self._events = None

    def __getstate__(self):
        return {
            **self.__dict__,
            "_h5": None,
            "_events": None,
        }

    def __del__(self):
        self.close()

    def __len__(self):
        return self.n_samples

    def _read_sequence(self, start, end, cutoff, entity_start):
        self._open_h5_if_needed()

        rows = slice(start, end)

        read_start = start - int(
            start > entity_start and "delta_time" in self.preprocessor.continuous_fields
        )

        timestamps = self._events["timestamp"][read_start:end]
        previous = timestamps[0]
        timestamps = timestamps[start - read_start :]

        continuous, categorical = self.preprocessor.transform(
            timestamps,
            self._events["value"][rows] if "value" in self._events else None,
            {
                field: self._events[field][rows]
                for field in self.preprocessor.categorical_fields
            },
            cutoff,
            previous_timestamp=previous,
        )

        return {
            "continuous": continuous,
            "categorical": categorical,
        }

    def __getitem__(self, index):
        index = int(index)

        if not 0 <= index < len(self):
            raise IndexError(index)

        start = entity_start = int(self.start_indices[index])
        end = int(self.end_indices[index])
        cutoff = self.cutoffs[index]

        if self.window_size is not None:
            start = max(start, end - self.window_size)

        sample = self._read_sequence(start, end, cutoff, entity_start)
        sample["sample_index"] = int(self.sample_indices[index])

        if self.targets is not None:
            sample["target"] = float(self.targets[index])

        return sample

    def get_dataloader(
        self,
        batch_size=DEFAULT_BATCH_SIZE,
        num_workers=DEFAULT_NUM_WORKERS,
        rank=0,
        world_size=1,
        seed=DEFAULT_SEED,
        training=True,
        shuffle=None,
        drop_last=False,
        sampler_drop_last=False,
        pin_memory=DEFAULT_PIN_MEMORY,
        persistent_workers=DEFAULT_PERSISTENT_WORKERS,
        prefetch_factor=DEFAULT_PREFETCH_FACTOR,
    ) -> DataLoader:
        if not 0 <= rank < world_size:
            raise ValueError("Invalid rank or world_size.")

        shuffle = training if shuffle is None else shuffle

        if not training and (shuffle or drop_last or sampler_drop_last):
            raise ValueError("Evaluation must preserve every sample.")

        sampler = None

        if world_size > 1:
            sampler = (
                DistributedSampler(
                    self,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=shuffle,
                    seed=seed,
                    drop_last=sampler_drop_last,
                )
                if training
                else DistributedEvalSampler(self, rank, world_size)
            )

        worker_kwargs = (
            {
                "prefetch_factor": prefetch_factor,
                "multiprocessing_context": DEFAULT_MULTIPROCESSING_CONTEXT,
            }
            if num_workers > 0
            else {}
        )

        return DataLoader(
            self,
            batch_size=batch_size,
            num_workers=num_workers,
            sampler=sampler,
            shuffle=shuffle if sampler is None else False,
            drop_last=drop_last,
            pin_memory=pin_memory,
            collate_fn=self._get_collate_fn(),
            persistent_workers=persistent_workers and num_workers > 0,
            generator=torch.Generator().manual_seed(seed + rank),
            **worker_kwargs,
        )

    def _get_collate_fn(self):
        return collate_sequences

    def concat(self, other):
        if (
            type(self) is not type(other)
            or self.h5_path != other.h5_path
            or self.window_size != other.window_size
        ):
            raise ValueError("Incompatible sequence datasets.")

        dataset = copy(self)

        dataset.sample_indices = np.concatenate(
            [self.sample_indices, other.sample_indices]
        )
        dataset.start_indices = np.concatenate(
            [self.start_indices, other.start_indices]
        )
        dataset.end_indices = np.concatenate([self.end_indices, other.end_indices])
        dataset.cutoffs = np.concatenate([self.cutoffs, other.cutoffs])
        dataset.targets = (
            np.concatenate([self.targets, other.targets])
            if self.targets is not None
            else None
        )

        dataset.n_samples = len(dataset.sample_indices)

        return dataset


def collate_sequences(batch):
    continuous = [item["continuous"] for item in batch]
    lengths = torch.tensor([len(x) for x in continuous])

    continuous = pad_sequence(
        continuous,
        batch_first=True,
        padding_value=0.0,
    )

    categorical = pad_sequence(
        [item["categorical"] for item in batch],
        batch_first=True,
        padding_value=PAD_ID,
    )

    result = {
        "continuous": continuous,
        "categorical": categorical,
        "padding_mask": torch.arange(continuous.size(1))[None, :] >= lengths[:, None],
        "sample_index": torch.tensor([item["sample_index"] for item in batch]),
    }

    if "target" in batch[0]:
        result["target"] = torch.tensor(
            [item["target"] for item in batch],
            dtype=torch.float32,
        )

    return result
