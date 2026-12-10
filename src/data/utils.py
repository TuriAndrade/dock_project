import numpy as np

from ..config import DEFAULT_SEED, DEFAULT_DATA_FRACTION


def subsample_indices(
    indices,
    data_fraction=DEFAULT_DATA_FRACTION,
    seed=DEFAULT_SEED,
):
    if not 0 < data_fraction <= 1:
        raise ValueError("data_fraction must be in (0, 1].")

    indices = np.asarray(indices, dtype=np.int64)

    n_samples = int(len(indices) * data_fraction)

    if n_samples == 0:
        raise ValueError("Empty dataset after subsampling.")

    if data_fraction == 1:
        return indices

    rng = np.random.default_rng(seed)
    positions = rng.permutation(len(indices))[:n_samples]

    return indices[np.sort(positions)]
