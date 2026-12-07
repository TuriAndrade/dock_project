from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT, DATA_DIR, DEFAULT_SEED, TABULAR_SAMPLES_DATASET


def load_tabular_data(
    seed=DEFAULT_SEED,
    data_dir=DATA_DIR,
) -> pd.DataFrame:
    path = PROJECT_ROOT / Path(data_dir) / f"seed_{seed}"

    return pd.read_csv(
        path / f"{TABULAR_SAMPLES_DATASET}.csv",
        float_precision="round_trip",
    )
