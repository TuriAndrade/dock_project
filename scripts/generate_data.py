import argparse
from pathlib import Path

from src.config import (
    DATA_DIR,
    DEFAULT_SEED,
    N_ENTITIES,
    N_PROFILES,
    DEFAULT_OUTPUT_MODE,
    GENERATION_BATCH_SIZE,
    H5_CHUNK_SIZE,
)

from src.data import (
    generate_csv_data,
    generate_h5_data,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--n-entities", type=int, default=N_ENTITIES)
    parser.add_argument("--n-profiles", type=int, default=N_PROFILES)
    parser.add_argument(
        "--mode",
        choices=("csv", "h5"),
        default=DEFAULT_OUTPUT_MODE,
    )
    parser.add_argument("--batch-size", type=int, default=GENERATION_BATCH_SIZE)
    parser.add_argument("--chunk-size", type=int, default=H5_CHUNK_SIZE)

    args = parser.parse_args()

    kwargs = dict(
        seed=args.seed,
        data_dir=args.output_dir,
        n_entities=args.n_entities,
        n_profiles=args.n_profiles,
        batch_size=args.batch_size,
    )

    if args.mode == "csv":
        path = generate_csv_data(**kwargs)
    else:
        path = generate_h5_data(
            **kwargs,
            chunk_size=args.chunk_size,
        )

    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
