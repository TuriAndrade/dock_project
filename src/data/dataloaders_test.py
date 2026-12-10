import random

import numpy as np
import pandas as pd
import pytest
import torch

from ..config import (
    EVENTS_DATASET,
    EVENT_LABELS_DATASET,
    PRETRAINING_SAMPLES_DATASET,
    SUPERVISED_SAMPLES_DATASET,
    CUTOFFS,
    DECISION_TIME,
    PREDICTION_HORIZON,
    MAX_CONFIRMATION_DELAY,
    TABULAR_WINDOWS,
    VALUE_FLOOR,
    MIN_STD,
    TIME_SCALE,
    CATEGORY_OFFSET,
    UNK_ID,
    PAD_ID,
)
from .generate_data import generate_csv_data, generate_h5_data
from .tabular_dataloader import TabularDataset
from .sequence_dataloader import SequenceDataset
from .sequence_pretraining_dataloader import SequencePretrainingDataset


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")

    kwargs = dict(data_dir=root, n_entities=32, batch_size=1024)

    csv_path = generate_csv_data(**kwargs)
    generate_h5_data(**kwargs)

    events = pd.read_csv(
        csv_path / f"{EVENTS_DATASET}.csv",
        float_precision="round_trip",
    )

    labels = pd.read_csv(
        csv_path / f"{EVENT_LABELS_DATASET}.csv",
        float_precision="round_trip",
    )

    return root, csv_path, events, labels


def expected_sequence(history, cutoff, preprocessor):
    timestamps = history.timestamp.to_numpy()

    features = {
        "value": (
            np.log(history.value.clip(lower=VALUE_FLOOR).to_numpy())
            - preprocessor.value_mean
        )
        / preprocessor.value_std,
        "delta_time": np.log1p(np.diff(timestamps, prepend=timestamps[0])),
        "recency": np.log1p(cutoff - timestamps),
        "absolute_time": timestamps / TIME_SCALE,
    }

    continuous = np.column_stack(
        [features[field] for field in preprocessor.continuous_fields]
    ).astype(np.float32)

    categorical = []

    for field in preprocessor.categorical_fields:
        mapping = {
            value: i + CATEGORY_OFFSET
            for i, value in enumerate(preprocessor.vocabularies[field])
        }

        categorical.append([mapping.get(value, UNK_ID) for value in history[field]])

    return continuous, np.column_stack(categorical).astype(np.int64)


def assert_sequence(batch, index, continuous, categorical):
    mask = batch["padding_mask"][index]

    assert mask.dtype == torch.bool

    torch.testing.assert_close(
        mask,
        torch.arange(len(mask)) >= len(continuous),
    )

    torch.testing.assert_close(
        batch["continuous"][index, ~mask],
        torch.from_numpy(continuous),
    )

    torch.testing.assert_close(
        batch["categorical"][index, ~mask],
        torch.from_numpy(categorical),
    )

    assert (batch["continuous"][index, mask] == 0).all()
    assert (batch["categorical"][index, mask] == PAD_ID).all()


def test_tabular(data):
    root, _, events, labels = data

    dataset = TabularDataset(data_dir=root)
    X, y = dataset.get_data()

    expected_pairs = {
        (entity, cutoff)
        for cutoff in CUTOFFS
        for entity in events.loc[events.timestamp <= cutoff, "entity_id"].unique()
    }

    assert len(dataset) == len(expected_pairs)
    assert set(zip(dataset.rows.entity_id, dataset.rows.cutoff)) == expected_pairs

    assert X.shape == (len(dataset), len(dataset.feature_names))
    assert y.shape == (len(dataset),)
    assert np.isfinite(X).all()

    for i, row in enumerate(dataset.rows.itertuples()):
        entity = events[events.entity_id == row.entity_id]
        history = entity[entity.timestamp <= row.cutoff]

        future = entity[
            (entity.timestamp > row.cutoff)
            & (entity.timestamp <= row.cutoff + PREDICTION_HORIZON)
        ]

        frauds = labels[(labels.entity_id == row.entity_id) & (labels.is_fraud == 1)]

        assert y[i] == row.target == int(future.event_id.isin(frauds.event_id).any())

        assert row.label_available_at == (
            row.cutoff + PREDICTION_HORIZON + MAX_CONFIRMATION_DELAY
        )

        expected = []

        for window in TABULAR_WINDOWS:
            recent = history[history.timestamp > row.cutoff - window]
            values = np.log(recent.value.clip(lower=VALUE_FLOOR))

            expected.extend(
                [
                    len(recent),
                    values.mean() if len(recent) else 0,
                    values.max() if len(recent) else 0,
                    recent.channel.mean() if len(recent) else 0,
                ]
            )

        expected.extend(
            [
                len(history),
                history.mcc.nunique(),
                np.log(history.value.clip(lower=VALUE_FLOOR)).mean(),
                (frauds.confirmation_timestamp <= row.cutoff).sum(),
            ]
        )

        np.testing.assert_allclose(X[i], expected)


def test_preprocessing(data):
    root, _, events, _ = data

    dataset = SequenceDataset(data_dir=root)
    preprocessor = dataset.preprocessor

    history = events[events.timestamp <= DECISION_TIME]
    values = np.log(history.value.clip(lower=VALUE_FLOOR))

    np.testing.assert_allclose(preprocessor.value_mean, values.mean())

    np.testing.assert_allclose(
        preprocessor.value_std,
        max(values.to_numpy().std(), MIN_STD),
    )

    for field in preprocessor.categorical_fields:
        np.testing.assert_array_equal(
            preprocessor.vocabularies[field],
            np.unique(history[field]),
        )

    dataset.close()


def test_supervised_subsampling(data):
    root, csv_path, _, _ = data

    samples = pd.read_csv(csv_path / f"{SUPERVISED_SAMPLES_DATASET}.csv")

    kwargs = dict(
        data_dir=root,
        cutoffs=CUTOFFS,
        label_available_by=DECISION_TIME,
        subset_seed=42,
    )

    eligible = np.flatnonzero(
        samples.cutoff.isin(CUTOFFS) & (samples.label_available_at <= DECISION_TIME)
    )

    permutation = np.random.default_rng(42).permutation(len(eligible))
    previous = set(eligible)

    for fraction in (1.0, 0.5, 0.25, 0.125):
        tabular = TabularDataset(**kwargs, data_fraction=fraction)
        sequence = SequenceDataset(**kwargs, data_fraction=fraction)

        expected = eligible[np.sort(permutation[: int(len(eligible) * fraction)])]

        np.testing.assert_array_equal(sequence.sample_indices, expected)

        assert len(tabular) == len(sequence) == len(expected)
        assert set(sequence.sample_indices) <= previous

        previous = set(sequence.sample_indices)

        columns = ["entity_id", "cutoff", "target"]

        np.testing.assert_array_equal(
            tabular.rows[columns].to_numpy(),
            samples.iloc[expected][columns].to_numpy(),
        )

        np.testing.assert_array_equal(
            tabular.y,
            sequence.targets,
        )

        sequence.close()


@pytest.mark.parametrize("window_size", [None, 8])
def test_sequence(data, window_size):
    root, csv_path, events, _ = data

    samples = pd.read_csv(csv_path / f"{SUPERVISED_SAMPLES_DATASET}.csv")

    dataset = SequenceDataset(
        data_dir=root,
        cutoffs=(DECISION_TIME,),
        window_size=window_size,
    )

    expected_indices = np.flatnonzero(samples.cutoff == DECISION_TIME)
    seen = []

    for batch in dataset.get_dataloader(batch_size=8, training=False):
        assert batch["target"].dtype == torch.float32

        for i, index in enumerate(batch["sample_index"].tolist()):
            row = samples.iloc[index]

            history = events[
                (events.entity_id == row.entity_id) & (events.timestamp <= row.cutoff)
            ]

            continuous, categorical = expected_sequence(
                history, row.cutoff, dataset.preprocessor
            )

            if window_size is not None:
                continuous = continuous[-window_size:]
                categorical = categorical[-window_size:]

            assert batch["target"][i].item() == row.target
            assert_sequence(batch, i, continuous, categorical)

            seen.append(index)

    np.testing.assert_array_equal(seen, expected_indices)

    dataset.close()


def test_pretraining_subsampling(data):
    root, csv_path, _, _ = data

    samples = pd.read_csv(csv_path / f"{PRETRAINING_SAMPLES_DATASET}.csv")

    lengths = (samples.end_index - samples.start_index).to_numpy()

    min_view_size = int(np.median(lengths)) // 2
    eligible = np.flatnonzero(lengths >= 2 * min_view_size)

    assert 4 <= len(eligible) < len(samples)

    permutation = np.random.default_rng(42).permutation(len(eligible))
    previous = set(eligible)

    for fraction in (1.0, 0.5, 0.25):
        dataset = SequencePretrainingDataset(
            data_dir=root,
            view_size=min_view_size,
            min_view_size=min_view_size,
            data_fraction=fraction,
            subset_seed=42,
        )

        expected = eligible[np.sort(permutation[: int(len(eligible) * fraction)])]

        np.testing.assert_array_equal(dataset.sample_indices, expected)

        assert len(dataset) == len(expected)
        assert set(dataset.sample_indices) <= previous
        assert dataset.targets is None

        previous = set(dataset.sample_indices)

        dataset.close()


@pytest.mark.parametrize("view_size", [8, 30, 1000])
def test_pretraining_views(data, view_size):
    root, csv_path, events, _ = data

    samples = pd.read_csv(csv_path / f"{PRETRAINING_SAMPLES_DATASET}.csv")

    dataset = SequencePretrainingDataset(
        data_dir=root,
        view_size=view_size,
        min_view_size=8,
    )

    recency_index = dataset.preprocessor.continuous_fields.index("recency")
    seen = []

    random.seed(0)

    for batch in dataset.get_dataloader(batch_size=4, training=False):
        B = len(batch["sample_index"])

        assert "target" not in batch
        assert batch["continuous"].shape[0] == 2 * B
        assert batch["categorical"].shape[0] == 2 * B
        assert batch["padding_mask"].shape[0] == 2 * B

        for i, index in enumerate(batch["sample_index"].tolist()):
            row = samples.iloc[index]

            assert row.cutoff == DECISION_TIME

            history = events[
                (events.entity_id == row.entity_id) & (events.timestamp <= row.cutoff)
            ]

            continuous, categorical = expected_sequence(
                history, row.cutoff, dataset.preprocessor
            )

            length = min(view_size, len(history) // 2)
            starts = []

            for j in (i, i + B):
                first_recency = batch["continuous"][j, 0, recency_index].item()

                start = int(
                    np.abs(continuous[:, recency_index] - first_recency).argmin()
                )

                end = start + length

                assert length >= 8
                assert end <= len(history)

                assert_sequence(
                    batch,
                    j,
                    continuous[start:end],
                    categorical[start:end],
                )

                starts.append(start)

            assert abs(starts[0] - starts[1]) >= length

            seen.append(index)

    np.testing.assert_array_equal(seen, dataset.sample_indices)

    dataset.close()


def test_dynamic_pretraining_views(data):
    root, _, _, _ = data

    dataset = SequencePretrainingDataset(
        data_dir=root,
        view_size=8,
        min_view_size=8,
    )

    index = int((dataset.end_indices - dataset.start_indices).argmax())
    recency_index = dataset.preprocessor.continuous_fields.index("recency")

    random.seed(0)
    pairs = set()

    for _ in range(16):
        sample = dataset[index]

        pairs.add(
            tuple(
                sample[view]["continuous"][0, recency_index].item()
                for view in ("view_a", "view_b")
            )
        )

    assert len(pairs) > 1

    dataset.close()


@pytest.mark.parametrize("num_workers", [0, 2])
def test_pretraining_reproducibility(data, num_workers):
    root, _, _, _ = data

    dataset = SequencePretrainingDataset(data_dir=root)

    def collect():
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        return list(
            dataset.get_dataloader(
                batch_size=5,
                num_workers=num_workers,
                seed=42,
                training=True,
                drop_last=True,
            )
        )

    first, second = collect(), collect()

    assert len(first) == len(second) == len(dataset) // 5
    assert len(first) > 0

    seen = []

    for a, b in zip(first, second):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

        seen.extend(a["sample_index"].tolist())

    assert len(seen) == len(set(seen))
    assert set(seen) <= set(dataset.sample_indices)

    dataset.close()


@pytest.mark.parametrize(
    "dataset_cls",
    [TabularDataset, SequenceDataset, SequencePretrainingDataset],
)
@pytest.mark.parametrize("fraction", [0, -0.5, 1.5, float("nan"), 1e-10])
def test_invalid_fraction(data, dataset_cls, fraction):
    root, _, _, _ = data

    with pytest.raises(ValueError):
        dataset_cls(data_dir=root, data_fraction=fraction)


@pytest.mark.parametrize(
    "view_size,min_view_size",
    [(0, 1), (8, 0), (8, 9), (8.5, 1), (8, 1.5)],
)
def test_invalid_pretraining_sizes(data, view_size, min_view_size):
    root, _, _, _ = data

    with pytest.raises(ValueError):
        SequencePretrainingDataset(
            data_dir=root,
            view_size=view_size,
            min_view_size=min_view_size,
        )


def test_pretraining_no_valid_histories(data):
    root, csv_path, _, _ = data

    samples = pd.read_csv(csv_path / f"{PRETRAINING_SAMPLES_DATASET}.csv")

    max_length = int((samples.end_index - samples.start_index).max())
    min_view_size = max_length // 2 + 1

    with pytest.raises(ValueError):
        SequencePretrainingDataset(
            data_dir=root,
            view_size=min_view_size,
            min_view_size=min_view_size,
        )


@pytest.mark.parametrize(
    "dataset_cls",
    [SequenceDataset, SequencePretrainingDataset],
)
def test_invalid_index(data, dataset_cls):
    root, _, _, _ = data

    dataset = dataset_cls(data_dir=root)

    with pytest.raises(IndexError):
        dataset[-1]

    with pytest.raises(IndexError):
        dataset[len(dataset)]

    dataset.close()
