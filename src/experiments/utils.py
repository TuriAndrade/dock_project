import json
import random
from pathlib import Path

import numpy as np
import torch

from ..utils import save_json, eligible_cutoffs

from ..config import (
    DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_DATA_FRACTION,
    DECISION_TIME,
)


def load_dataset_split(
    dataset_cls,
    data_dir=DATA_DIR,
    data_seed=DEFAULT_SEED,
    data_fraction=DEFAULT_DATA_FRACTION,
    subset_seed=DEFAULT_SEED,
    final=False,
    **data_params,
):
    cutoffs = eligible_cutoffs()

    common = dict(
        data_dir=data_dir,
        data_seed=data_seed,
        **data_params,
    )

    supervised = dict(
        label_available_by=DECISION_TIME,
        data_fraction=data_fraction,
        subset_seed=subset_seed,
    )

    train = dataset_cls(
        cutoffs=cutoffs[:-1],
        **common,
        **supervised,
    )

    val = dataset_cls(
        cutoffs=cutoffs[-1:],
        **common,
        **supervised,
    )

    if not final:
        return train, val

    test = dataset_cls(
        cutoffs=[DECISION_TIME],
        **common,
    )

    return train.concat(val), test


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def preprocessing_metadata(preprocessor) -> dict:
    return {
        "categorical_fields": list(preprocessor.categorical_fields),
        "continuous_fields": list(preprocessor.continuous_fields),
        "time_scale": float(preprocessor.time_scale),
        "value_mean": float(preprocessor.value_mean),
        "value_std": float(preprocessor.value_std),
        "value_floor": float(preprocessor.value_floor),
        "vocabularies": {
            field: vocab.tolist() for field, vocab in preprocessor.vocabularies.items()
        },
    }


def prepare_run(save_dir, config, artifacts=(), override=False):
    """Prepare a run or return its completed results."""
    save_dir = Path(save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(json.dumps(config, allow_nan=False))

    config_path = save_dir / "config.json"
    results_path = save_dir / "results.json"

    if not override and config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))

        if existing != config:
            raise ValueError(
                f"Configuration mismatch in {save_dir}. "
                "Use override=True or another directory."
            )

        if results_path.is_file() and all(
            (save_dir / name).is_file() and (save_dir / name).stat().st_size > 0
            for name in artifacts
        ):
            try:
                results = json.loads(results_path.read_text(encoding="utf-8"))

                if isinstance(results, dict) and results:
                    return results

            except ValueError:
                pass

    # Remove incomplete or obsolete run artifacts before restarting.
    generated = [
        results_path,
        save_dir / "results.tmp",
        save_dir / "config.tmp",
        save_dir / "losses.pdf",
        save_dir / "plots.pdf",
        save_dir / "predictions.npz",
        *save_dir.glob("checkpoint_*.pt"),
        *save_dir.glob("checkpoint_*.pt.tmp"),
        *save_dir.glob("checkpoint_*.joblib"),
    ]

    for path in generated:
        path.unlink(missing_ok=True)

    save_json(config_path, config)

    return None
