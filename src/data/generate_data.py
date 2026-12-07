import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ..config import (
    PROJECT_ROOT,
    DATA_DIR,
    DEFAULT_SEED,
    N_ENTITIES,
    N_PROFILES,
    N_DAYS,
    MIN_CONFIRMATION_DELAY,
    MAX_CONFIRMATION_DELAY,
    N_MCC,
    N_MERCHANTS,
    MCC_CONCENTRATION,
    MERCHANT_CONCENTRATION,
    PROFILE_MEANS,
    PROFILE_RATES,
    PROFILE_BASE_RISKS,
    FRAGILITY_STD,
    LOG_VALUE_STD,
    CHANNEL_BASE_PROB,
    CHANNEL_PROFILE_STEP,
    DRIFT_DAY,
    DRIFT_PROFILE,
    DRIFT_LOGIT_SHIFT,
    VALUE_LOGIT_WEIGHT,
    CHANNEL_LOGIT_WEIGHT,
    FRAUD_LOG_VALUE_SHIFT,
    FRAUD_LOG_VALUE_STD,
    CUTOFFS,
    PREDICTION_HORIZON,
    DECISION_TIME,
    TABULAR_WINDOWS,
    VALUE_FLOOR,
    MIN_STD,
    H5_FILENAME,
    EVENTS_DATASET,
    EVENT_LABELS_DATASET,
    METADATA_DATASET,
    SUPERVISED_SAMPLES_DATASET,
    PRETRAINING_SAMPLES_DATASET,
    TABULAR_SAMPLES_DATASET,
    CONFIG_DATASET,
    PREPROCESSING_DATASET,
    H5_CHUNK_SIZE,
    H5_COMPRESSION,
    GENERATION_BATCH_SIZE,
)


def get_feature_columns(windows=TABULAR_WINDOWS):
    return [
        f"{name}_{window}"
        for window in windows
        for name in (
            "n_events",
            "mean_log_value",
            "max_log_value",
            "mean_channel",
        )
    ] + [
        "n_events_total",
        "n_unique_mcc",
        "mean_log_value_total",
        "n_confirmed_frauds",
    ]


SAMPLE_FIELDS = [
    ("entity_id", "i8"),
    ("cutoff", "i8"),
    ("target", "i8"),
    ("label_available_at", "i8"),
]

INDEX_FIELDS = [
    ("start_index", "i8"),
    ("end_index", "i8"),
]

STREAMING_TABLES = {
    EVENTS_DATASET: np.dtype(
        [
            ("entity_id", "i8"),
            ("event_id", "i8"),
            ("timestamp", "f8"),
            ("mcc", "i8"),
            ("merchant", "i8"),
            ("value", "f8"),
            ("channel", "i8"),
        ]
    ),
    EVENT_LABELS_DATASET: np.dtype(
        [
            ("event_id", "i8"),
            ("entity_id", "i8"),
            ("is_fraud", "i8"),
            ("confirmation_timestamp", "f8"),
        ]
    ),
    METADATA_DATASET: np.dtype(
        [
            ("entity_id", "i8"),
            *INDEX_FIELDS,
        ]
    ),
    SUPERVISED_SAMPLES_DATASET: np.dtype(SAMPLE_FIELDS + INDEX_FIELDS),
    PRETRAINING_SAMPLES_DATASET: np.dtype(SAMPLE_FIELDS[:2] + INDEX_FIELDS),
    TABULAR_SAMPLES_DATASET: np.dtype(
        SAMPLE_FIELDS + [(name, "f8") for name in get_feature_columns()]
    ),
}


def _generate_entities(seed, n_entities, n_profiles):
    """Generate one entity at a time, preserving the original RNG order."""
    if n_entities < 1 or not 1 <= n_profiles <= len(PROFILE_MEANS):
        raise ValueError("Invalid number of entities or profiles.")

    rng = np.random.default_rng(seed)

    mcc_preferences = rng.dirichlet(
        np.ones(N_MCC) * MCC_CONCENTRATION,
        n_profiles,
    )

    merchant_preferences = rng.dirichlet(
        np.ones(N_MERCHANTS) * MERCHANT_CONCENTRATION,
        n_profiles,
    )

    means = np.asarray(PROFILE_MEANS)
    rates = np.asarray(PROFILE_RATES)
    base_risks = np.asarray(PROFILE_BASE_RISKS)

    profiles = rng.integers(0, n_profiles, n_entities)
    fragility = rng.normal(0, FRAGILITY_STD, n_entities)

    next_event_id = 0

    for entity_id, profile in enumerate(profiles):
        n = rng.poisson(rates[profile] * N_DAYS)

        timestamps = np.sort(rng.uniform(0, N_DAYS, n))
        mcc = rng.choice(N_MCC, n, p=mcc_preferences[profile])
        merchants = rng.choice(N_MERCHANTS, n, p=merchant_preferences[profile])
        values = np.exp(rng.normal(means[profile], LOG_VALUE_STD, n))

        channels = (
            rng.random(n) < CHANNEL_BASE_PROB + CHANNEL_PROFILE_STEP * profile
        ).astype(int)

        shift = np.where(
            timestamps >= DRIFT_DAY,
            DRIFT_LOGIT_SHIFT if profile == DRIFT_PROFILE else 0.0,
            0.0,
        )

        logits = (
            base_risks[profile]
            + fragility[entity_id]
            + shift
            + VALUE_LOGIT_WEIGHT * (np.log(values) - means[profile])
            + CHANNEL_LOGIT_WEIGHT * channels
        )

        fraud = rng.random(n) < 1 / (1 + np.exp(-logits))

        values = np.where(
            fraud,
            values * np.exp(rng.normal(FRAUD_LOG_VALUE_SHIFT, FRAUD_LOG_VALUE_STD, n)),
            values,
        )

        confirmations = np.where(
            fraud,
            timestamps + rng.uniform(MIN_CONFIRMATION_DELAY, MAX_CONFIRMATION_DELAY, n),
            np.nan,
        )

        if n == 0:
            continue

        event_ids = np.arange(next_event_id, next_event_id + n)
        entities = np.full(n, entity_id, dtype=np.int64)

        next_event_id += n

        events = np.rec.fromarrays(
            [entities, event_ids, timestamps, mcc, merchants, values, channels],
            dtype=STREAMING_TABLES[EVENTS_DATASET],
        )

        labels = np.rec.fromarrays(
            [event_ids, entities, fraud.astype(int), confirmations],
            dtype=STREAMING_TABLES[EVENT_LABELS_DATASET],
        )

        yield events, labels


def _prepare_entity(events, labels):
    """Construct samples and tabular features for a single entity."""
    entity_id = events["entity_id"][0]
    start = events["event_id"][0]

    timestamps = events["timestamp"]
    fraud = labels["is_fraud"] == 1
    confirmations = labels["confirmation_timestamp"]

    log_values = np.log(np.maximum(events["value"], VALUE_FLOOR))
    channels = events["channel"]

    supervised, pretraining, tabular = [], [], []

    for cutoff in CUTOFFS:
        end = np.searchsorted(timestamps, cutoff, side="right")

        if end == 0:
            continue

        future_end = np.searchsorted(
            timestamps,
            cutoff + PREDICTION_HORIZON,
            side="right",
        )

        sample = (
            entity_id,
            cutoff,
            int(fraud[end:future_end].any()),
            cutoff + PREDICTION_HORIZON + MAX_CONFIRMATION_DELAY,
        )

        supervised.append((*sample, start, start + end))

        features = []

        for window in TABULAR_WINDOWS:
            left = np.searchsorted(timestamps, cutoff - window, side="right")

            values = log_values[left:end]

            features.extend(
                (
                    len(values),
                    values.mean() if len(values) else 0,
                    values.max() if len(values) else 0,
                    channels[left:end].mean() if len(values) else 0,
                )
            )

        features.extend(
            (
                end,
                len(np.unique(events["mcc"][:end])),
                log_values[:end].mean(),
                np.count_nonzero(fraud & (confirmations <= cutoff)),
            )
        )

        tabular.append((*sample, *features))

    end = np.searchsorted(timestamps, DECISION_TIME, side="right")

    if end:
        pretraining.append((entity_id, DECISION_TIME, start, start + end))

    rows = {
        METADATA_DATASET: [(entity_id, start, start + len(events))],
        SUPERVISED_SAMPLES_DATASET: supervised,
        PRETRAINING_SAMPLES_DATASET: pretraining,
        TABULAR_SAMPLES_DATASET: tabular,
    }

    return {
        EVENTS_DATASET: events,
        EVENT_LABELS_DATASET: labels,
        **{
            name: np.array(values, dtype=STREAMING_TABLES[name])
            for name, values in rows.items()
        },
    }


class _PreprocessingStats:
    """Fit preprocessing statistics incrementally from generated events."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = 0.0

        self.vocabularies = {field: set() for field in ("mcc", "merchant", "channel")}

    def update(self, events):
        mask = events["timestamp"] <= DECISION_TIME

        values = np.log(np.maximum(events["value"][mask], VALUE_FLOOR))

        n = len(values)

        if not n:
            return

        mean = values.mean(dtype=np.float64)
        delta = mean - self.mean
        total = self.count + n

        self.m2 += (
            np.square(values - mean).sum(dtype=np.float64)
            + delta**2 * self.count * n / total
        )

        self.mean += delta * n / total
        self.count = total

        for field, vocab in self.vocabularies.items():
            vocab.update(np.unique(events[field][mask]).tolist())

    def finalize(self):
        if not self.count:
            raise ValueError("No events available at DECISION_TIME.")

        return dict(
            value_mean=float(self.mean),
            value_std=float(max(np.sqrt(self.m2 / self.count), MIN_STD)),
            fit_cutoff=DECISION_TIME,
            value_floor=VALUE_FLOOR,
            min_std=MIN_STD,
            **{
                f"{field}_vocabulary": sorted(vocab)
                for field, vocab in self.vocabularies.items()
            },
        )


def _generate_batches(seed, n_entities, n_profiles, batch_size):
    """Buffer complete entities up to the configured row budget."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    buffers = {name: [] for name in STREAMING_TABLES}
    size = 0

    for events, labels in _generate_entities(seed, n_entities, n_profiles):
        tables = _prepare_entity(events, labels)

        for name, rows in tables.items():
            buffers[name].append(rows)
            size += len(rows)

        if size >= batch_size:
            yield {name: np.concatenate(rows) for name, rows in buffers.items()}

            buffers = {name: [] for name in STREAMING_TABLES}
            size = 0

    if size:
        yield {name: np.concatenate(rows) for name, rows in buffers.items()}


def _output_dir(seed, data_dir):
    path = PROJECT_ROOT / Path(data_dir) / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _generation_config(seed, n_entities, n_profiles):
    return dict(
        seed=seed,
        n_entities=n_entities,
        n_profiles=n_profiles,
        n_days=N_DAYS,
        n_mcc=N_MCC,
        n_merchants=N_MERCHANTS,
        mcc_concentration=MCC_CONCENTRATION,
        merchant_concentration=MERCHANT_CONCENTRATION,
        profile_means=PROFILE_MEANS,
        profile_rates=PROFILE_RATES,
        profile_base_risks=PROFILE_BASE_RISKS,
        fragility_std=FRAGILITY_STD,
        log_value_std=LOG_VALUE_STD,
        channel_base_prob=CHANNEL_BASE_PROB,
        channel_profile_step=CHANNEL_PROFILE_STEP,
        drift_day=DRIFT_DAY,
        drift_profile=DRIFT_PROFILE,
        drift_logit_shift=DRIFT_LOGIT_SHIFT,
        value_logit_weight=VALUE_LOGIT_WEIGHT,
        channel_logit_weight=CHANNEL_LOGIT_WEIGHT,
        fraud_log_value_shift=FRAUD_LOG_VALUE_SHIFT,
        fraud_log_value_std=FRAUD_LOG_VALUE_STD,
        min_confirmation_delay=MIN_CONFIRMATION_DELAY,
        max_confirmation_delay=MAX_CONFIRMATION_DELAY,
        cutoffs=CUTOFFS,
        horizon=PREDICTION_HORIZON,
        decision_time=DECISION_TIME,
        tabular_windows=TABULAR_WINDOWS,
        value_floor=VALUE_FLOOR,
    )


def _key_values(params):
    return {
        "key": list(params),
        "value": [json.dumps(v) for v in params.values()],
    }


def generate_csv_data(
    seed=DEFAULT_SEED,
    data_dir=DATA_DIR,
    n_entities=N_ENTITIES,
    n_profiles=N_PROFILES,
    batch_size=GENERATION_BATCH_SIZE,
):
    """Generate and save one CSV per logical table."""
    path = _output_dir(seed, data_dir)
    stats = _PreprocessingStats()

    for name, dtype in STREAMING_TABLES.items():
        pd.DataFrame.from_records(np.empty(0, dtype=dtype)).to_csv(
            path / f"{name}.csv",
            index=False,
        )

    for batch in _generate_batches(seed, n_entities, n_profiles, batch_size):
        stats.update(batch[EVENTS_DATASET])

        for name, rows in batch.items():
            pd.DataFrame.from_records(rows).to_csv(
                path / f"{name}.csv",
                mode="a",
                header=False,
                index=False,
            )

    for name, params in (
        (CONFIG_DATASET, _generation_config(seed, n_entities, n_profiles)),
        (PREPROCESSING_DATASET, stats.finalize()),
    ):
        pd.DataFrame(_key_values(params)).to_csv(
            path / f"{name}.csv",
            index=False,
        )

    return path


def generate_h5_data(
    seed=DEFAULT_SEED,
    data_dir=DATA_DIR,
    n_entities=N_ENTITIES,
    n_profiles=N_PROFILES,
    batch_size=GENERATION_BATCH_SIZE,
    chunk_size=H5_CHUNK_SIZE,
    compression=H5_COMPRESSION,
):
    """Generate and append bounded batches directly to HDF5."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    path = _output_dir(seed, data_dir) / H5_FILENAME
    stats = _PreprocessingStats()

    with h5py.File(path, "w") as h5:
        for name, dtype in STREAMING_TABLES.items():
            group = h5.create_group(name, track_order=True)

            for field in dtype.names:
                group.create_dataset(
                    field,
                    shape=(0,),
                    maxshape=(None,),
                    dtype=dtype[field],
                    chunks=(chunk_size,),
                    compression=compression,
                )

        for batch in _generate_batches(seed, n_entities, n_profiles, batch_size):
            stats.update(batch[EVENTS_DATASET])

            for name, rows in batch.items():
                if not len(rows):
                    continue

                for field in rows.dtype.names:
                    dataset = h5[name][field]
                    start = len(dataset)

                    dataset.resize(start + len(rows), axis=0)
                    dataset[start:] = rows[field]

        for name, params in (
            (CONFIG_DATASET, _generation_config(seed, n_entities, n_profiles)),
            (PREPROCESSING_DATASET, stats.finalize()),
        ):
            group = h5.create_group(name, track_order=True)

            for key, values in _key_values(params).items():
                group.create_dataset(
                    key,
                    data=np.asarray(values, dtype="S"),
                )

    return path
