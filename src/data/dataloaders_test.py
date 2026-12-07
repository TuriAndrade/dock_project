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

    mappings = {
        field: {
            value: index + CATEGORY_OFFSET
            for index, value in enumerate(preprocessor.vocabularies[field])
        }
        for field in preprocessor.categorical_fields
    }

    fraud_ids = labels.loc[labels.is_fraud == 1, "event_id"]

    seen = []

    try:
        for batch in dataset.get_dataloader(batch_size=4, training=False):
            batch_size, seq_len, _ = batch["continuous"].shape

            assert batch["continuous"].shape == (
                batch_size,
                seq_len,
                len(preprocessor.continuous_fields),
            )

            assert batch["categorical"].shape == (
                batch_size,
                seq_len,
                len(preprocessor.categorical_fields),
            )

            assert batch["padding_mask"].shape == (batch_size, seq_len)
            assert batch["sample_index"].shape == (batch_size,)

            assert batch["continuous"].dtype == torch.float32
            assert batch["categorical"].dtype == torch.long
            assert batch["padding_mask"].dtype == torch.bool
            assert batch["sample_index"].dtype == torch.long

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

                t = history.timestamp.to_numpy()

                features = {
                    "value": (
                        np.log(history.value.clip(lower=VALUE_FLOOR).to_numpy())
                        - preprocessor.value_mean
                    )
                    / preprocessor.value_std,
                    "delta_time": np.log1p(np.diff(t, prepend=t[0])),
                    "recency": np.log1p(row.cutoff - t),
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
                    categorical[:, j] = [
                        mappings[field].get(v, UNK_ID) for v in history[field]
                    ]

                if window_size is not None:
                    continuous = continuous[-window_size:]
                    categorical = categorical[-window_size:]

                valid = ~batch["padding_mask"][i].numpy()

                np.testing.assert_array_equal(
                    valid,
                    np.arange(len(valid)) < len(continuous),
                )

                np.testing.assert_allclose(
                    batch["continuous"][i, valid].numpy(),
                    continuous,
                )

                np.testing.assert_array_equal(
                    batch["categorical"][i, valid].numpy(),
                    categorical,
                )

                assert (batch["continuous"][i, ~valid] == 0).all()
                assert (batch["categorical"][i, ~valid] == PAD_ID).all()

                seen.append(index)

    finally:
        dataset.close()

    assert seen == expected_indices


@pytest.mark.parametrize(
    "sample_indices,exception",
    [
        ([-1], IndexError),
        ([10**9], IndexError),
        ([0.5], ValueError),
        ([[0, 1]], ValueError),
    ],
)
def test_invalid_sample_indices(data, sample_indices, exception):
    _, _, h5_path, _, _ = data
    preprocessor = EventPreprocessor().load(h5_path)

    with pytest.raises(exception):
        SequenceDataset(
            h5_path,
            preprocessor,
            sample_indices=sample_indices,
        )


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
