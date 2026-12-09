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
from .generate_data import (
    generate_csv_data,
    generate_h5_data,
    get_feature_columns,
)
from .tabular_dataloader import load_tabular_data
from .sequence_dataloader import EventPreprocessor, SequenceDataset
from .sequence_pretraining_dataloader import SequencePretrainingDataset


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")

    kwargs = dict(data_dir=root, n_entities=32, batch_size=1024)

    csv_path = generate_csv_data(**kwargs)
    h5_path = generate_h5_data(**kwargs)

    events = pd.read_csv(
        csv_path / f"{EVENTS_DATASET}.csv",
        float_precision="round_trip",
    )

    labels = pd.read_csv(
        csv_path / f"{EVENT_LABELS_DATASET}.csv",
        float_precision="round_trip",
    )

    return root, csv_path, h5_path, events, labels


def expected_sequence(history, cutoff, preprocessor):
    t = history.timestamp.to_numpy()

    features = {
        "value": (
            np.log(history.value.clip(lower=VALUE_FLOOR).to_numpy())
            - preprocessor.value_mean
        )
        / preprocessor.value_std,
        "delta_time": np.log1p(np.diff(t, prepend=t[0])),
        "recency": np.log1p(cutoff - t),
        "absolute_time": t / TIME_SCALE,
    }

    continuous = np.column_stack(
        [features[f] for f in preprocessor.continuous_fields]
    ).astype(np.float32)

    categorical = np.empty(
        (len(t), len(preprocessor.categorical_fields)),
        dtype=np.int64,
    )

    for j, field in enumerate(preprocessor.categorical_fields):
        mapping = {
            value: index + CATEGORY_OFFSET
            for index, value in enumerate(preprocessor.vocabularies[field])
        }

        categorical[:, j] = [mapping.get(v, UNK_ID) for v in history[field]]

    return continuous, categorical


def assert_batch_shapes(batch, n_sequences, preprocessor):
    _, seq_len, _ = batch["continuous"].shape

    assert batch["continuous"].shape == (
        n_sequences,
        seq_len,
        len(preprocessor.continuous_fields),
    )

    assert batch["categorical"].shape == (
        n_sequences,
        seq_len,
        len(preprocessor.categorical_fields),
    )

    assert batch["padding_mask"].shape == (n_sequences, seq_len)

    assert batch["continuous"].dtype == torch.float32
    assert batch["categorical"].dtype == torch.long
    assert batch["padding_mask"].dtype == torch.bool
    assert batch["sample_index"].dtype == torch.long


def assert_sequence(batch, index, continuous, categorical):
    valid = ~batch["padding_mask"][index].numpy()

    np.testing.assert_array_equal(
        valid,
        np.arange(len(valid)) < len(continuous),
    )

    np.testing.assert_allclose(
        batch["continuous"][index, valid].numpy(),
        continuous,
    )

    np.testing.assert_array_equal(
        batch["categorical"][index, valid].numpy(),
        categorical,
    )

    assert (batch["continuous"][index, ~valid] == 0).all()
    assert (batch["categorical"][index, ~valid] == PAD_ID).all()


def test_tabular(data):
    root, _, _, events, labels = data

    samples = load_tabular_data(data_dir=root)
    columns = get_feature_columns()

    expected_pairs = {
        (entity, cutoff)
        for cutoff in CUTOFFS
        for entity in events.loc[events.timestamp <= cutoff, "entity_id"].unique()
    }

    assert len(samples) == len(expected_pairs)
    assert set(zip(samples.entity_id, samples.cutoff)) == expected_pairs

    for row in samples.itertuples():
        entity = events.loc[events.entity_id == row.entity_id]

        history = entity.loc[entity.timestamp <= row.cutoff]

        future = entity.loc[
            (entity.timestamp > row.cutoff)
            & (entity.timestamp <= row.cutoff + PREDICTION_HORIZON)
        ]

        frauds = labels.loc[
            (labels.entity_id == row.entity_id) & (labels.is_fraud == 1)
        ]

        assert row.target == int(frauds.event_id.isin(future.event_id).any())

        assert row.label_available_at == (
            row.cutoff + PREDICTION_HORIZON + MAX_CONFIRMATION_DELAY
        )

        expected = []

        for window in TABULAR_WINDOWS:
            recent = history.loc[history.timestamp > row.cutoff - window]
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

        np.testing.assert_allclose(
            [getattr(row, col) for col in columns],
            expected,
        )


def test_preprocessing(data):
    _, _, h5_path, events, _ = data

    preprocessor = EventPreprocessor().load(h5_path)

    history = events.loc[events.timestamp <= DECISION_TIME]
    values = np.log(history.value.clip(lower=VALUE_FLOOR).to_numpy())

    np.testing.assert_allclose(preprocessor.value_mean, values.mean())
    np.testing.assert_allclose(
        preprocessor.value_std,
        max(values.std(), MIN_STD),
    )

    for field in preprocessor.categorical_fields:
        np.testing.assert_array_equal(
            preprocessor.vocabularies[field],
            np.unique(history[field]),
        )


@pytest.mark.parametrize(
    "sample_group",
    [PRETRAINING_SAMPLES_DATASET, SUPERVISED_SAMPLES_DATASET],
    ids=["ssl", "supervised"],
)
@pytest.mark.parametrize("window_size", [None, 8])
@pytest.mark.parametrize("subset", [False, True])
def test_sequence(data, sample_group, window_size, subset):
    _, csv_path, h5_path, events, labels = data

    samples = pd.read_csv(csv_path / f"{sample_group}.csv")
    preprocessor = EventPreprocessor().load(h5_path)

    supervised = sample_group == SUPERVISED_SAMPLES_DATASET

    sample_indices = (
        np.array([len(samples) - 1, 0, len(samples) // 2, 0]) if subset else None
    )

    expected_indices = sample_indices.tolist() if subset else list(range(len(samples)))

    dataset = SequenceDataset(
        h5_path,
        preprocessor,
        sample_group,
        window_size=window_size,
        sample_indices=sample_indices,
    )

    assert len(dataset) == len(expected_indices)

    fraud_ids = labels.loc[labels.is_fraud == 1, "event_id"]

    seen = []

    try:
        for batch in dataset.get_dataloader(batch_size=4, training=False):
            batch_size = len(batch["sample_index"])

            assert_batch_shapes(batch, batch_size, preprocessor)

            assert batch["sample_index"].shape == (batch_size,)
            assert ("target" in batch) == supervised

            if supervised:
                assert batch["target"].shape == (batch_size,)
                assert batch["target"].dtype == torch.float32

            for i, index in enumerate(batch["sample_index"].tolist()):
                row = samples.iloc[index]

                entity = events.loc[events.entity_id == row.entity_id]
                history = entity.loc[entity.timestamp <= row.cutoff]

                if supervised:
                    future = entity.loc[
                        (entity.timestamp > row.cutoff)
                        & (entity.timestamp <= row.cutoff + PREDICTION_HORIZON)
                    ]

                    target = int(future.event_id.isin(fraud_ids).any())

                    assert batch["target"][i].item() == row.target == target

                else:
                    assert row.cutoff == DECISION_TIME

                continuous, categorical = expected_sequence(
                    history,
                    row.cutoff,
                    preprocessor,
                )

                if window_size is not None:
                    continuous = continuous[-window_size:]
                    categorical = categorical[-window_size:]

                assert_sequence(batch, i, continuous, categorical)

                seen.append(index)

    finally:
        dataset.close()

    assert seen == expected_indices


@pytest.mark.parametrize("view_size", [8, 30, 1000])
@pytest.mark.parametrize("subset", [False, True])
def test_sequence_pretraining(data, view_size, subset):
    _, csv_path, h5_path, events, _ = data

    samples = pd.read_csv(csv_path / f"{PRETRAINING_SAMPLES_DATASET}.csv")

    preprocessor = EventPreprocessor().load(h5_path)

    min_view_size = 8

    sample_indices = (
        np.array([len(samples) - 1, 0, len(samples) // 2])
        if subset
        else np.arange(len(samples))
    )

    lengths = (samples.end_index - samples.start_index).to_numpy()

    expected_indices = sample_indices[lengths[sample_indices] >= 2 * min_view_size]

    dataset = SequencePretrainingDataset(
        h5_path,
        preprocessor,
        view_size=view_size,
        min_view_size=min_view_size,
        sample_indices=sample_indices,
    )

    assert len(dataset) == len(expected_indices)
    assert dataset.targets is None

    np.testing.assert_array_equal(
        dataset.sample_indices,
        expected_indices,
    )

    recency_index = preprocessor.continuous_fields.index("recency")

    seen = []

    try:
        for batch in dataset.get_dataloader(batch_size=4, training=False):
            batch_size = len(batch["sample_index"])

            assert_batch_shapes(batch, 2 * batch_size, preprocessor)

            assert batch["sample_index"].shape == (batch_size,)
            assert "target" not in batch

            for i, index in enumerate(batch["sample_index"].tolist()):
                row = samples.iloc[index]

                assert row.cutoff == DECISION_TIME

                history = events.loc[
                    (events.entity_id == row.entity_id)
                    & (events.timestamp <= row.cutoff)
                ]

                continuous, categorical = expected_sequence(
                    history,
                    row.cutoff,
                    preprocessor,
                )

                length = min(view_size, len(history) // 2)

                assert length >= min_view_size

                starts = []

                # First B rows are A views; next B rows are B views.
                for j in (i, i + batch_size):
                    valid = ~batch["padding_mask"][j]

                    assert valid.sum().item() == length

                    # Identify the subsequence through its first recency.
                    first_recency = batch["continuous"][j, 0, recency_index].item()

                    start = int(
                        np.abs(continuous[:, recency_index] - first_recency).argmin()
                    )

                    end = start + length

                    assert end <= len(history)

                    assert_sequence(
                        batch,
                        j,
                        continuous[start:end],
                        categorical[start:end],
                    )

                    starts.append(start)

                a, b = starts

                # Both views must be contiguous and disjoint.
                assert a + length <= b or b + length <= a

                seen.append(index)

    finally:
        dataset.close()

    assert seen == expected_indices.tolist()


def test_pretraining_filtering(data):
    _, csv_path, h5_path, _, _ = data

    samples = pd.read_csv(csv_path / f"{PRETRAINING_SAMPLES_DATASET}.csv")

    preprocessor = EventPreprocessor().load(h5_path)

    lengths = (samples.end_index - samples.start_index).to_numpy()

    # Choose a threshold that excludes short histories.
    min_view_size = int(np.sort(lengths)[-2]) // 2

    expected = np.flatnonzero(lengths >= 2 * min_view_size)

    assert 2 <= len(expected) < len(samples)

    dataset = SequencePretrainingDataset(
        h5_path,
        preprocessor,
        view_size=min_view_size,
        min_view_size=min_view_size,
    )

    try:
        assert len(dataset) == len(expected)

        np.testing.assert_array_equal(
            dataset.sample_indices,
            expected,
        )

        np.testing.assert_array_equal(
            dataset.start_indices,
            samples.start_index.to_numpy()[expected],
        )

        np.testing.assert_array_equal(
            dataset.end_indices,
            samples.end_index.to_numpy()[expected],
        )

        np.testing.assert_array_equal(
            dataset.cutoffs,
            samples.cutoff.to_numpy()[expected],
        )

        for sample in dataset:
            assert len(sample["view_a"]["continuous"]) == min_view_size
            assert len(sample["view_b"]["continuous"]) == min_view_size

    finally:
        dataset.close()


def test_pretraining_dynamic_sampling(data):
    _, _, h5_path, _, _ = data

    preprocessor = EventPreprocessor().load(h5_path)

    dataset = SequencePretrainingDataset(
        h5_path,
        preprocessor,
        view_size=8,
        min_view_size=8,
    )

    lengths = dataset.end_indices - dataset.start_indices

    index = int(lengths.argmax())

    assert lengths[index] > 2 * dataset.view_size

    recency_index = preprocessor.continuous_fields.index("recency")

    random.seed(0)

    try:
        pairs = set()

        for _ in range(16):
            sample = dataset[index]

            pair = tuple(
                sample[view]["continuous"][0, recency_index].item()
                for view in ("view_a", "view_b")
            )

            pairs.add(pair)

            assert sample["sample_index"] == dataset.sample_indices[index]
            assert "target" not in sample

        # Repeated accesses should generate different positive pairs.
        assert len(pairs) > 1

    finally:
        dataset.close()


@pytest.mark.parametrize("num_workers", [0, 2])
def test_pretraining_reproducibility(data, num_workers):
    _, _, h5_path, _, _ = data

    preprocessor = EventPreprocessor().load(h5_path)

    dataset = SequencePretrainingDataset(
        h5_path,
        preprocessor,
        view_size=30,
        min_view_size=8,
    )

    def collect(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        return list(
            dataset.get_dataloader(
                batch_size=5,
                num_workers=num_workers,
                seed=seed,
                training=True,
                drop_last=True,
            )
        )

    try:
        first = collect(0)
        second = collect(0)

        assert len(first) == len(second) == len(dataset) // 5
        assert len(first) > 0

        seen = []

        for a, b in zip(first, second):
            assert a.keys() == b.keys()

            for key in a:
                torch.testing.assert_close(
                    a[key],
                    b[key],
                    rtol=0,
                    atol=0,
                )

            assert_batch_shapes(a, 10, preprocessor)
            assert a["sample_index"].shape == (5,)

            seen.extend(a["sample_index"].tolist())

        # Every entity must appear at most once per epoch.
        assert len(seen) == len(set(seen))
        assert set(seen).issubset(dataset.sample_indices.tolist())

    finally:
        dataset.close()


@pytest.mark.parametrize(
    "dataset_cls",
    [SequenceDataset, SequencePretrainingDataset],
    ids=["sequence", "pretraining"],
)
@pytest.mark.parametrize(
    "sample_indices,exception",
    [
        ([-1], IndexError),
        ([10**9], IndexError),
        ([0.5], ValueError),
        ([[0, 1]], ValueError),
    ],
)
def test_invalid_sample_indices(
    data,
    dataset_cls,
    sample_indices,
    exception,
):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    with pytest.raises(exception):
        dataset_cls(
            h5_path,
            preprocessor,
            sample_indices=sample_indices,
        )


@pytest.mark.parametrize(
    "view_size,min_view_size",
    [
        (0, 1),
        (-1, 1),
        (8, 0),
        (8, -1),
        (8, 9),
        (8.5, 1),
        (8, 1.5),
        (None, 1),
        (True, 1),
    ],
)
def test_invalid_pretraining_sizes(data, view_size, min_view_size):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    with pytest.raises(ValueError):
        SequencePretrainingDataset(
            h5_path,
            preprocessor,
            view_size=view_size,
            min_view_size=min_view_size,
        )


def test_pretraining_duplicate_indices(data):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    with pytest.raises(ValueError):
        SequencePretrainingDataset(
            h5_path,
            preprocessor,
            min_view_size=1,
            sample_indices=[0, 0, 1],
        )


@pytest.mark.parametrize(
    "sample_indices",
    [[], [0]],
)
def test_pretraining_insufficient_entities(data, sample_indices):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    with pytest.raises(ValueError):
        SequencePretrainingDataset(
            h5_path,
            preprocessor,
            sample_indices=sample_indices,
        )


def test_pretraining_no_valid_histories(data):
    _, csv_path, h5_path, _, _ = data

    samples = pd.read_csv(csv_path / f"{PRETRAINING_SAMPLES_DATASET}.csv")

    preprocessor = EventPreprocessor().load(h5_path)

    max_length = int((samples.end_index - samples.start_index).max())

    min_view_size = max_length // 2 + 1

    with pytest.raises(ValueError):
        SequencePretrainingDataset(
            h5_path,
            preprocessor,
            view_size=min_view_size,
            min_view_size=min_view_size,
        )


def test_pretraining_invalid_index(data):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    dataset = SequencePretrainingDataset(h5_path, preprocessor)

    try:
        with pytest.raises(IndexError):
            dataset[-1]

        with pytest.raises(IndexError):
            dataset[len(dataset)]

    finally:
        dataset.close()


def test_empty_subset(data):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    dataset = SequenceDataset(
        h5_path,
        preprocessor,
        sample_indices=[],
    )

    assert len(dataset) == 0
    assert list(dataset.get_dataloader(training=False)) == []

    with pytest.raises(IndexError):
        dataset[0]
