"""Hierarchical Transformer tuning and final evaluation."""

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np

from src.config import (
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_EVAL_SEEDS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    TUNING_DIR,
)
from src.models import TransformerModel
from src.trainers import SequenceTrainer, SequenceTrainerConfig, save_loss_plots
from src.tuning import (
    eligible_cutoffs,
    SequenceTraining,
    seed_everything,
    load_sequence_split,
    build_sequence_model,
    Trial,
    TuningLauncher,
)


MODEL_NAME = "transformer"

GRID = {
    "model_dim": [32, 64, 128],
    "num_layers": [1, 2, 4],
    "dropout": [0.1, 0.3],
    "lr": [1e-4, 3e-4, 1e-3],
}

WINDOW_SIZES = [30, 60, None]


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--max-processes", type=int, default=10)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if min(args.batch_size, args.epochs, args.max_processes) < 1:
        parser.error("Batch size, epochs and max-processes must be positive.")

    if (
        min(
            args.num_workers, args.patience, args.seed, args.data_seed, *args.eval_seeds
        )
        < 0
    ):
        parser.error("Workers, patience and seeds must be nonnegative.")

    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("--eval-seeds must be unique.")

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


def select_best(results):
    return max(
        results,
        key=lambda r: (r["val_metrics"]["ap"], -r["val_loss"]),
    )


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


def refit(args, params, seed, save_dir):
    seed_everything(seed)

    train, test, preprocessor = load_sequence_split(
        args.data_seed,
        args.data_dir,
        final=True,
        data_params=params["data_params"],
    )

    try:
        model = build_sequence_model(
            TransformerModel,
            preprocessor,
            params["model_params"],
        )

        trainer = SequenceTrainer(
            SequenceTrainerConfig(
                model=model,
                **params["trainer_params"],
            )
        )

        loader_params = dict(
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=seed,
            pin_memory=True,
        )

        fit = trainer.fit(train.get_dataloader(training=True, **loader_params))

        evaluation = trainer.eval(
            test.get_dataloader(training=False, **loader_params),
            plots_path=save_dir / f"plots_seed_{seed}.pdf",
            predictions_path=(
                save_dir / f"predictions_seed_{seed}.npz"
                if args.save_predictions
                else None
            ),
        )

        checkpoint = save_dir / f"model_seed_{seed}.pt"

        trainer.save(
            checkpoint,
            metadata={
                "model": MODEL_NAME,
                **params,
                "seed": seed,
                "data_seed": args.data_seed,
                "preprocessing": {
                    "categorical_fields": preprocessor.categorical_fields,
                    "continuous_fields": preprocessor.continuous_fields,
                    "time_scale": preprocessor.time_scale,
                    "value_mean": preprocessor.value_mean,
                    "value_std": preprocessor.value_std,
                    "value_floor": preprocessor.value_floor,
                    "vocabularies": {
                        k: v.tolist() for k, v in preprocessor.vocabularies.items()
                    },
                },
            },
        )

        return {
            "seed": seed,
            "model_path": str(checkpoint),
            "n_refit_samples": len(train),
            "history": fit["history"],
            **evaluation,
        }

    finally:
        train.close()
        test.close()


def main():
    args = arguments()

    save_dir = (
        args.save_dir
        or TUNING_DIR
        / MODEL_NAME
        / f"data_seed_{args.data_seed}"
        / f"tuning_seed_{args.seed}"
    ).resolve()

    save_dir.mkdir(parents=True, exist_ok=args.override)
    (save_dir / "results.json").unlink(missing_ok=True)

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
        verbose=False,
    )

    fixed_trainer_params = dict(
        device="cuda:0",
        epochs=args.epochs,
        patience=args.patience,
        weight_decay=1e-4,
        lr_schedule="constant",
        wd_schedule="constant",
        precision="fp32",
        grad_accum_steps=1,
        grad_clip=1.0,
        verbose=False,
    )

    trial_rows = []

    def run_round(configurations, round_id):
        trials = [
            Trial(
                fn=SequenceTraining(**common, **params).run,
                estimated_vram=None,
            )
            for params in configurations
        ]

        completed, failed = launch(trials, args)

        trial_rows.extend(
            {
                "round": round_id,
                "status": "completed" if t.result is not None else "failed",
                "attempts": t.attempts,
                "seed": args.seed,
                "data_seed": args.data_seed,
                "model_params": t.fn.__self__.model_params,
                "trainer_params": t.fn.__self__.trainer_params,
                "data_params": t.fn.__self__.data_params,
                **(t.result if t.result is not None else {"error": t.error}),
            }
            for t in trials
        )

        save_json(save_dir / "trials.json", trial_rows)

        return [t.result for t in completed]

    # Round 1: architecture and optimization.
    configurations = [
        {
            "model_params": {
                "embedding_params": {
                    "categorical_dims": {
                        "mcc": 16,
                        "merchant": 16,
                        "channel": 4,
                    },
                    "continuous_dim": 16,
                    "model_dim": p["model_dim"],
                    "dropout": p["dropout"],
                },
                "num_layers": p["num_layers"],
                "num_heads": 4,
                "ffn_ratio": 4,
                "sequence_pooling": "mean",
                "norm_first": True,
                "positional_encoding": "none",
                "dropout": p["dropout"],
            },
            "trainer_params": {
                **fixed_trainer_params,
                "lr": p["lr"],
            },
            "data_params": {"window_size": None},
        }
        for p in grid_search(GRID)
    ]

    round1 = run_round(configurations, round_id=1)

    if not round1:
        raise RuntimeError("All first-round trials failed. See trials.json.")

    best_model = select_best(round1)

    # Round 2: window size, reusing the full-history result.
    configurations = [
        {
            "model_params": best_model["model_params"],
            "trainer_params": best_model["trainer_params"],
            "data_params": {"window_size": window_size},
        }
        for window_size in WINDOW_SIZES
        if window_size is not None
    ]

    round2 = run_round(configurations, round_id=2)

    best = select_best([best_model, *round2])

    save_loss_plots(
        best["history"],
        save_dir / "losses.pdf",
        title=f"{MODEL_NAME.upper()} - Best Tuning Trial",
    )

    # Final refitting on all mature labels.
    final_params = {
        "model_params": best["model_params"],
        "data_params": best["data_params"],
        "trainer_params": {
            **best["trainer_params"],
            "epochs": best["best_iteration"],
            "patience": 0,
        },
    }

    refit_trials = [
        Trial(
            fn=refit,
            kwargs=dict(
                args=args,
                params=final_params,
                seed=seed,
                save_dir=save_dir,
            ),
            estimated_vram=None,
        )
        for seed in args.eval_seeds
    ]

    _, failed = launch(refit_trials, args)

    save_json(
        save_dir / "refit_trials.json",
        [
            {
                "seed": t.kwargs["seed"],
                "attempts": t.attempts,
                "status": "completed" if t.result is not None else "failed",
                **(t.result if t.result is not None else {"error": t.error}),
            }
            for t in refit_trials
        ],
    )

    if failed:
        raise RuntimeError("Final refitting failed. See refit_trials.json.")

    evaluations = [t.result for t in refit_trials]

    metrics = {}

    for name in evaluations[0]["metrics"]:
        values = [r["metrics"][name] for r in evaluations]
        metrics[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    cutoffs = eligible_cutoffs()
    n_completed = len(round1) + len(round2)

    results = {
        "model": MODEL_NAME,
        "data_dir": str(args.data_dir),
        "data_seed": args.data_seed,
        "tuning_seed": args.seed,
        "eval_seeds": args.eval_seeds,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "save_predictions": args.save_predictions,
        "decision_time": DECISION_TIME,
        "train_cutoffs": cutoffs[:-1],
        "val_cutoff": cutoffs[-1],
        "refit_cutoffs": cutoffs,
        "test_cutoff": DECISION_TIME,
        "best_model_trial": best_model,
        "best_trial": best,
        "final_model_params": final_params["model_params"],
        "final_trainer_params": final_params["trainer_params"],
        "final_data_params": final_params["data_params"],
        "n_refit_samples": evaluations[0]["n_refit_samples"],
        "n_completed_trials": n_completed,
        "n_failed_trials": len(trial_rows) - n_completed,
        "test_results": evaluations,
        "test_metrics": metrics,
    }

    save_json(save_dir / "results.json", results)

    print(f"Best validation metrics: {best['val_metrics']}")
    print(f"Best data parameters: {best['data_params']}")
    print(f"Test metrics: {metrics}")
    print(f"Results saved to {save_dir}")

    return results


if __name__ == "__main__":
    # Import using the canonical module name for launcher pickling.
    from scripts.transformer_model_tuning import main

    main()
