"""Tune LightGBM and refit the selected model on mature labels."""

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
    EXPERIMENTS_DIR,
)
from src.data.generate_data import get_feature_columns
from src.models import LightGBMModel
from src.trainers import TabularTrainer, TabularTrainerConfig
from src.tuning.tabular_training import (
    TabularTraining,
    eligible_cutoffs,
    load_tabular_split,
)
from src.tuning.tuning_launcher import Trial, TuningLauncher


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    parser.add_argument("--max-processes", type=int, default=4)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if args.max_processes < 1:
        parser.error("--max-processes must be positive.")

    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("--eval-seeds must be unique.")

    if min(args.data_seed, args.seed, *args.eval_seeds) < 0:
        parser.error("Seeds must be nonnegative.")

    return args


def grid_search(grid):
    for values in product(*grid.values()):
        yield dict(zip(grid, values))


def main():
    args = arguments()

    save_dir = (
        args.save_dir
        or EXPERIMENTS_DIR
        / "lightgbm"
        / f"data_seed_{args.data_seed}"
        / f"tuning_seed_{args.seed}"
    ).resolve()

    save_dir.mkdir(parents=True, exist_ok=args.override)

    n_cpus = len(os.sched_getaffinity(0))
    max_processes = min(args.max_processes, n_cpus)
    n_jobs = min(4, max(1, n_cpus // max_processes))

    # Hyperparameter search.
    fixed_params = dict(
        n_estimators=2000,
        max_depth=5,
        early_stopping_rounds=50,
        n_jobs=n_jobs,
    )

    grid = {
        "learning_rate": [0.01, 0.03, 0.1],
        "num_leaves": [3, 7, 15, 31],
        "min_child_samples": [10, 20, 50, 100],
        "reg_lambda": [0.0, 1.0, 10.0],
    }

    trials = [
        Trial(
            fn=TabularTraining(
                model_cls=LightGBMModel,
                model_params={**fixed_params, **params},
                seed=args.seed,
                data_seed=args.data_seed,
                data_dir=args.data_dir.resolve(),
                verbose=False,
            ).run,
            estimated_vram=0,
        )
        for params in grid_search(grid)
    ]

    completed, failed = TuningLauncher(
        trials,
        gpu_ids=[],
        max_processes=max_processes,
        initial_ram=1 << 30,
        interval=1,
        memory_tolerance=0.05,
        max_retries=1,
        verbose=args.verbose,
    ).run()

    # Save all trial results, including failures.
    trial_rows = [
        {
            "status": "completed" if t.result is not None else "failed",
            "attempts": t.attempts,
            "model_params": t.fn.__self__.model_params,
            "seed": args.seed,
            "data_seed": args.data_seed,
            **(t.result if t.result is not None else {"error": t.error}),
        }
        for t in trials
    ]

    (save_dir / "trials.json").write_text(
        json.dumps(trial_rows, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    if not completed:
        raise RuntimeError("All LightGBM trials failed. See trials.json.")

    # Select by validation AP, breaking ties by validation loss.
    best = max(
        (t.result for t in trials if t.result is not None),
        key=lambda r: (r["val_metrics"]["ap"], -r["val_loss"]),
    )

    final_params = {
        **best["model_params"],
        "n_estimators": best["best_iteration"],
        "early_stopping_rounds": 0,
    }

    # Refit on all eligible labels and evaluate on the held-out test set.
    (X, y), (X_test, y_test) = load_tabular_split(
        args.data_seed,
        args.data_dir,
        final=True,
    )

    evaluations = []

    for seed in args.eval_seeds:
        model = LightGBMModel(seed=seed, **final_params)

        trainer = TabularTrainer(
            TabularTrainerConfig(
                model=model,
                verbose=args.verbose,
            )
        )

        trainer.fit(X, y)

        evaluation = trainer.eval(
            X_test,
            y_test,
            plots_path=save_dir / f"plots_seed_{seed}.pdf",
            predictions_path=(
                save_dir / f"predictions_seed_{seed}.npz"
                if args.save_predictions
                else None
            ),
        )

        checkpoint = save_dir / f"model_seed_{seed}.joblib"
        trainer.save(checkpoint)

        evaluations.append(
            {
                "seed": seed,
                "model_path": str(checkpoint),
                **evaluation,
            }
        )

    # Aggregate metrics across model seeds.
    metrics = {}

    for name in evaluations[0]["metrics"]:
        values = [r["metrics"][name] for r in evaluations]

        metrics[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    cutoffs = eligible_cutoffs()

    results = {
        "model": "lightgbm",
        "data_dir": str(args.data_dir.resolve()),
        "data_seed": args.data_seed,
        "tuning_seed": args.seed,
        "eval_seeds": args.eval_seeds,
        "save_predictions": args.save_predictions,
        "feature_names": get_feature_columns(),
        "decision_time": DECISION_TIME,
        "train_cutoffs": cutoffs[:-1],
        "val_cutoff": cutoffs[-1],
        "refit_cutoffs": cutoffs,
        "test_cutoff": DECISION_TIME,
        "best_trial": best,
        "final_model_params": final_params,
        "n_refit_samples": len(y),
        "n_completed_trials": len(completed),
        "n_failed_trials": len(failed),
        "test_results": evaluations,
        "test_metrics": metrics,
    }

    (save_dir / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Best validation metrics: {best['val_metrics']}")
    print(f"Test metrics: {metrics}")
    print(f"Results saved to {save_dir}")

    return results


if __name__ == "__main__":
    main()
