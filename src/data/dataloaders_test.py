import numpy as np
import pandas as pd
import pytest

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
from .sequential_dataloader import EventPreprocessor, SequenceDataset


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
)
@pytest.mark.parametrize("window_size", [None, 8])
def test_sequential(data, sample_group, window_size):
    _, csv_path, h5_path, events, _ = data

    samples = pd.read_csv(csv_path / f"{sample_group}.csv")
    preprocessor = EventPreprocessor().load(h5_path)

    dataset = SequenceDataset(
        h5_path,
        preprocessor,
        sample_group,
        window_size=window_size,
    )

    assert len(dataset) == len(samples)

    seen = []

    try:
        for batch in dataset.get_dataloader(batch_size=4, training=False):
            for i, index in enumerate(batch["sample_index"].tolist()):
                row = samples.iloc[index]

                history = events.loc[
                    (events.entity_id == row.entity_id)
                    & (events.timestamp <= row.cutoff)
                ]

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
                    mapping = {
                        v: k + CATEGORY_OFFSET
                        for k, v in enumerate(preprocessor.vocabularies[field])
                    }

                    categorical[:, j] = [mapping.get(v, UNK_ID) for v in history[field]]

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

    assert seen == list(range(len(samples)))
