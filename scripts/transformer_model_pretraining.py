"""Transformer self-supervised pretraining grid."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

from src.config import (
    DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_NUM_WORKERS,
    PRETRAINING_DIR,
)
from src.models import TransformerModel
from src.trainers import InfoNCELoss, VICRegLoss, BehaviorStatisticsLoss
from src.tuning import (
    SequencePretraining,
    Trial,
    TuningLauncher,
)


MODEL_NAME = "transformer"

GRID = {
    "model_dim": [32, 64, 128],
    "num_layers": [1, 2, 4],
    "lr": [3e-4, 1e-3],
    "objective": ["infonce", "vicreg", "statistics"],
}

OBJECTIVES = {
    "infonce": (
        InfoNCELoss,
        {
            "temperature": 0.1,
        },
    ),
    "vicreg": (
        VICRegLoss,
        {
            "invariance_weight": 25.0,
            "variance_weight": 25.0,
            "covariance_weight": 1.0,
            "gamma": 1.0,
            "eps": 1e-4,
        },
    ),
    "statistics": (
        BehaviorStatisticsLoss,
        {
            "rate_weight": 1.0,
            "mean_weight": 1.0,
            "variance_weight": 1.0,
            "channel_weight": 1.0,
            "mcc_weight": 1.0,
            "eps": 1e-6,
        },
    ),
}


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--max-processes", type=int, default=20)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if args.batch_size < 2:
        parser.error("Batch size must be at least two.")

    if min(args.epochs, args.save_interval, args.max_processes) < 1:
        parser.error("Epochs, save interval and max-processes must be positive.")

    if min(args.num_workers, args.seed, args.data_seed) < 0:
        parser.error("Workers and seeds must be nonnegative.")

    if args.gpu_ids is not None and (
        min(args.gpu_ids) < 0 or len(set(args.gpu_ids)) != len(args.gpu_ids)
    ):
        parser.error("--gpu-ids must contain unique nonnegative indices.")

    if args.gpu_ids is None and "CUDA_VISIBLE_DEVICES" in os.environ:
        parser.error("Specify allocated physical GPU indices using --gpu-ids.")

    args.data_dir = args.data_dir.resolve()

    return args


def grid_search(grid):
    for values in product(*grid.values()):
        yield dict(zip(grid, values))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def launch(trials, args):
    return TuningLauncher(
        trials,
        gpu_ids=args.gpu_ids,
        max_processes=args.max_processes,
        initial_ram=2 << 30,
        initial_vram=2 << 30,
        interval=1,
        memory_tolerance=0.05,
        max_retries=1,
        verbose=args.verbose,
    ).run()


def main():
    args = arguments()

    save_dir = (
        args.save_dir
        or PRETRAINING_DIR
        / MODEL_NAME
        / f"data_seed_{args.data_seed}"
        / f"seed_{args.seed}"
    ).resolve()

    save_dir.mkdir(parents=True, exist_ok=True)

    n_cpus = len(os.sched_getaffinity(0))

    args.max_processes = min(
        args.max_processes,
        max(1, n_cpus // (args.num_workers + 1)),
    )

    threads = min(4, max(1, n_cpus // args.max_processes))

    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))

    common = dict(
        model_cls=TransformerModel,
        seed=args.seed,
        data_seed=args.data_seed,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        save_interval=args.save_interval,
    )

    fixed_trainer_params = dict(
        device="cuda:0",
        epochs=args.epochs,
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        lr_schedule="cosine",
        wd_schedule="constant",
        warmup_epochs=0,
        start_lr=1e-6,
        final_lr=1e-6,
        final_wd=0.0,
        precision="fp32",
        grad_accum_steps=1,
        grad_clip=1.0,
        verbose=False,
    )

    projector_params = {
        "hidden_dim": 128,
        "output_dim": 64,
    }

    data_params = {
        "view_size": 30,
        "min_view_size": 8,
    }

    configurations = list(grid_search(GRID))

    expected_dirs = {f"trial_{i}" for i in range(1, len(configurations) + 1)}

    unexpected_dirs = {
        path.name
        for path in save_dir.iterdir()
        if path.is_dir() and path.name.startswith("trial_")
    } - expected_dirs

    if unexpected_dirs:
        raise ValueError(
            f"Unexpected trial directories: {sorted(unexpected_dirs)}. "
            "Use another save directory."
        )

    experiments = []

    for trial_id, p in enumerate(configurations, 1):
        objective_cls, objective_params = OBJECTIVES[p["objective"]]

        model_params = {
            "embedding_params": {
                "categorical_dims": {
                    "mcc": 16,
                    "merchant": 16,
                    "channel": 4,
                },
                "continuous_dim": 16,
                "model_dim": p["model_dim"],
                "dropout": 0.1,
            },
            "num_layers": p["num_layers"],
            "num_heads": 4,
            "ffn_ratio": 4,
            "sequence_pooling": "mean",
            "norm_first": True,
            "positional_encoding": "none",
            "dropout": 0.1,
        }

        experiment = SequencePretraining(
            **common,
            objective_cls=objective_cls,
            model_params=model_params,
            projector_params=projector_params,
            objective_params=objective_params,
            trainer_params={
                **fixed_trainer_params,
                "lr": p["lr"],
            },
            data_params=data_params,
            save_dir=save_dir / f"trial_{trial_id}",
        )

        experiments.append(experiment)

    trial_rows = []
    pending = []

    for trial_id, experiment in enumerate(experiments, 1):
        cached = experiment.prepare(override=args.override)

        row = {
            "trial": trial_id,
            "status": "completed" if cached is not None else "pending",
            "skipped": cached is not None,
            "attempts": 0,
            "config": experiment.get_config(),
            "save_dir": str(experiment.save_dir),
            "results_path": str(experiment.save_dir / "results.json"),
        }

        trial_rows.append(row)

        if cached is None:
            pending.append(
                (
                    row,
                    Trial(
                        fn=experiment.run,
                        estimated_vram=None,
                    ),
                )
            )

    trials_path = save_dir / "trials.json"

    save_json(trials_path, trial_rows)

    print(f"Total trials: {len(experiments)}")
    print(f"Completed trials skipped: {len(experiments) - len(pending)}")
    print(f"Trials to launch: {len(pending)}")

    if pending:
        launch([trial for _, trial in pending], args)

        for row, trial in pending:
            row.update(
                status="completed" if trial.result is not None else "failed",
                attempts=trial.attempts,
            )

            if trial.result is None:
                row["error"] = str(trial.error)

    save_json(trials_path, trial_rows)

    n_completed = sum(row["status"] == "completed" for row in trial_rows)

    n_failed = len(trial_rows) - n_completed

    print(f"Completed trials: {n_completed}/{len(trial_rows)}")
    print(f"Failed trials: {n_failed}")
    print(f"Results saved to {save_dir}")

    if n_failed:
        raise RuntimeError("Some pretraining trials failed. See trials.json.")

    return trial_rows


if __name__ == "__main__":
    main()
