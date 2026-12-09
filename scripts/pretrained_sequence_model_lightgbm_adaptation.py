"""Tune LightGBM using pretrained sequence representations."""

import argparse
import hashlib
import json
import os
from itertools import product
from math import isfinite
from pathlib import Path

import numpy as np

from src.config import (
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_EVAL_SEEDS,
    DEFAULT_NUM_WORKERS,
    TABULAR_SAMPLES_DATASET,
    PRETRAINING_DIR,
    ADAPTATION_DIR,
)
from src.data import get_h5_path
from src.models import LightGBMModel
from src.trainers import TabularTrainer, TabularTrainerConfig
from src.tuning import (
    TabularTraining,
    eligible_cutoffs,
    load_tabular_split,
    Trial,
    TuningLauncher,
)
from src.tuning.pretrained_sequence_adaptation import (
    save_json,
    file_signature,
)
from scripts.pretrained_sequence_model_adaptation import (
    discover_checkpoints,
    select_best,
)


MODEL_NAME = "lightgbm"

GRID = {
    "learning_rate": [0.01, 0.03, 0.1],
    "num_leaves": [3, 7, 15, 31],
    "min_child_samples": [10, 20, 50, 100],
    "reg_lambda": [0.0, 1.0, 10.0],
}

FIXED_PARAMS = {
    "max_depth": 5,
}


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument("--model", choices=("gru", "transformer"), required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretraining-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretraining-dir", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    parser.add_argument("--checkpoints", choices=("last", "all"), default="last")
    parser.add_argument(
        "--feature-mode", choices=("embeddings", "both"), default="both"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-processes", type=int, default=50)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if min(args.batch_size, args.max_processes) < 1:
        parser.error("Batch size and max-processes must be positive.")

    if (
        min(
            args.data_seed,
            args.pretraining_seed,
            args.seed,
            args.num_workers,
            *args.eval_seeds,
        )
        < 0
    ):
        parser.error("Seeds and workers must be nonnegative.")

    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("--eval-seeds must be unique.")

    if args.window_size is not None and args.window_size < 1:
        parser.error("--window-size must be positive.")

    if args.gpu_ids is not None and (
        min(args.gpu_ids) < 0 or len(set(args.gpu_ids)) != len(args.gpu_ids)
    ):
        parser.error("--gpu-ids must contain unique nonnegative indices.")

    if args.device == "cpu" and args.gpu_ids is not None:
        parser.error("--gpu-ids cannot be used with CPU extraction.")

    if (
        args.device == "cuda"
        and args.gpu_ids is None
        and "CUDA_VISIBLE_DEVICES" in os.environ
    ):
        parser.error("Specify allocated physical GPU indices using --gpu-ids.")

    args.data_dir = args.data_dir.resolve()

    return args


def grid_search(grid):
    for values in product(*grid.values()):
        yield dict(zip(grid, values))


def launch(trials, args):
    return TuningLauncher(
        trials,
        gpu_ids=args.gpu_ids if args.device == "cuda" else [],
        max_processes=args.max_processes,
        initial_ram=2 << 30,
        initial_vram=2 << 30,
        interval=1,
        memory_tolerance=0.05,
        max_retries=1,
        verbose=args.verbose,
    ).run()


def load_cached(path, config):
    if not path.is_file():
        return None

    try:
        result = json.loads(path.read_text(encoding="utf-8"))

        if (
            result["config"] == config
            and result["best_iteration"] > 0
            and isfinite(result["val_loss"])
            and all(isfinite(v) for v in result["val_metrics"].values())
        ):
            return result

    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        pass

    return None


def run_trial(experiment, config, cache_path):
    result = experiment.run()

    result["config"] = config

    save_json(cache_path, result)

    return result


def embedding_params(args):
    return {
        "feature_mode": args.feature_mode,
        "device": "cuda:0" if args.device == "cuda" else "cpu",
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "window_size": args.window_size,
    }


def refit(args, model_cls, best, final_params, save_dir):
    # Extract final train/test embeddings only once for all evaluation seeds.
    (X, y), (X_test, y_test) = load_tabular_split(
        args.data_seed,
        args.data_dir,
        final=True,
        checkpoint_path=best["checkpoint_path"],
        **embedding_params(args),
    )

    evaluations = []

    for seed in args.eval_seeds:
        model = model_cls(seed=seed, **final_params)

        trainer = TabularTrainer(
            TabularTrainerConfig(
                model=model,
                verbose=False,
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

    return {
        "n_refit_samples": len(y),
        "evaluations": evaluations,
    }


def main(
    model_cls=LightGBMModel,
    model_name=MODEL_NAME,
    grid=GRID,
    fixed_params=FIXED_PARAMS,
):
    args = arguments()

    pretraining_dir = (
        args.pretraining_dir
        or PRETRAINING_DIR
        / args.model
        / f"data_seed_{args.data_seed}"
        / f"seed_{args.pretraining_seed}"
    ).resolve()

    save_dir = (
        args.save_dir
        or ADAPTATION_DIR
        / model_name
        / args.model
        / f"data_seed_{args.data_seed}"
        / f"pretraining_seed_{args.pretraining_seed}"
        / f"tuning_seed_{args.seed}"
        / f"checkpoints_{args.checkpoints}"
        / args.feature_mode
    ).resolve()

    if save_dir == pretraining_dir or pretraining_dir in save_dir.parents:
        raise ValueError("Adaptation and pretraining directories must be separate.")

    checkpoints = discover_checkpoints(
        pretraining_dir,
        args.checkpoints,
    )

    cache_dir = save_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    (save_dir / "results.json").unlink(missing_ok=True)

    n_cpus = len(os.sched_getaffinity(0))

    args.max_processes = min(
        args.max_processes,
        max(1, n_cpus // (args.num_workers + 1)),
    )

    n_jobs = min(
        4,
        max(1, n_cpus // args.max_processes),
    )

    os.environ.setdefault("OMP_NUM_THREADS", str(n_jobs))
    os.environ.setdefault("MKL_NUM_THREADS", str(n_jobs))

    fixed_params = {
        "n_estimators": 2000,
        "early_stopping_rounds": 50,
        "n_jobs": n_jobs,
        **fixed_params,
    }

    common = {
        "seed": args.seed,
        "data_seed": args.data_seed,
        "data_dir": args.data_dir,
        **embedding_params(args),
    }

    dataset_signature = {
        "h5": file_signature(
            get_h5_path(
                seed=args.data_seed,
                data_dir=args.data_dir,
            )
        ),
        "tabular": file_signature(
            args.data_dir / f"seed_{args.data_seed}" / f"{TABULAR_SAMPLES_DATASET}.csv"
        ),
    }

    trial_rows = []
    pending = []

    estimated_vram = None if args.device == "cuda" else 0

    for checkpoint_path, checkpoint_epoch in checkpoints:
        checkpoint_signature = file_signature(checkpoint_path)

        for params in grid_search(grid):
            model_params = {**fixed_params, **params}

            experiment = TabularTraining(
                model_cls=model_cls,
                model_params=model_params,
                checkpoint_path=checkpoint_path,
                verbose=False,
                **common,
            )

            config = {
                "model": model_name,
                "encoder": args.model,
                "model_params": model_params,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_epoch": checkpoint_epoch,
                "checkpoint_signature": checkpoint_signature,
                "dataset_signature": dataset_signature,
                **common,
                "data_dir": str(args.data_dir),
            }

            config_id = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode("utf-8")
            ).hexdigest()

            cache_path = cache_dir / f"{config_id}.json"

            if args.override:
                cache_path.unlink(missing_ok=True)

            cached = load_cached(cache_path, config)

            row = {
                "trial": len(trial_rows) + 1,
                "status": "completed" if cached is not None else "pending",
                "attempts": 0,
                "skipped": cached is not None,
                "config": config,
                **(cached if cached is not None else {}),
            }

            trial_rows.append(row)

            if cached is None:
                pending.append(
                    (
                        row,
                        Trial(
                            fn=run_trial,
                            kwargs={
                                "experiment": experiment,
                                "config": config,
                                "cache_path": cache_path,
                            },
                            estimated_vram=estimated_vram,
                        ),
                    )
                )

    trials_path = save_dir / "trials.json"

    save_json(trials_path, trial_rows)

    print(f"Pretrained checkpoints: {len(checkpoints)}")
    print(f"Total adaptation trials: {len(trial_rows)}")
    print(f"Completed trials skipped: {len(trial_rows) - len(pending)}")
    print(f"Trials to launch: {len(pending)}")

    if pending:
        launch([trial for _, trial in pending], args)

        for row, trial in pending:
            row.update(
                status="completed" if trial.result is not None else "failed",
                attempts=trial.attempts,
            )

            if trial.result is not None:
                row.update(trial.result)
            else:
                row["error"] = str(trial.error)

    save_json(trials_path, trial_rows)

    completed = [row for row in trial_rows if row["status"] == "completed"]

    n_failed = len(trial_rows) - len(completed)

    if n_failed:
        raise RuntimeError(
            f"{n_failed} adaptation trials failed. "
            "See trials.json and rerun to retry them."
        )

    # Select by validation AP, breaking ties by validation loss.
    best = select_best(completed)

    final_params = {
        **best["model_params"],
        "n_estimators": best["best_iteration"],
        "early_stopping_rounds": 0,
    }

    # Refit in a launcher worker to respect GPU allocation.
    refit_trial = Trial(
        fn=refit,
        kwargs={
            "args": args,
            "model_cls": model_cls,
            "best": best,
            "final_params": final_params,
            "save_dir": save_dir,
        },
        estimated_vram=estimated_vram,
    )

    _, failed = launch([refit_trial], args)

    if failed or refit_trial.result is None:
        save_json(
            save_dir / "refit_trials.json",
            {
                "status": "failed",
                "attempts": refit_trial.attempts,
                "error": str(refit_trial.error),
            },
        )

        raise RuntimeError("Final refitting failed. See refit_trials.json.")

    save_json(
        save_dir / "refit_trials.json",
        {
            "status": "completed",
            "attempts": refit_trial.attempts,
            **refit_trial.result,
        },
    )

    evaluations = refit_trial.result["evaluations"]

    metrics = {}

    for name in evaluations[0]["metrics"]:
        values = [r["metrics"][name] for r in evaluations]

        metrics[name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    cutoffs = eligible_cutoffs()

    results = {
        "model": model_name,
        "encoder": args.model,
        "data_dir": str(args.data_dir),
        "data_seed": args.data_seed,
        "pretraining_dir": str(pretraining_dir),
        "pretraining_seed": args.pretraining_seed,
        "tuning_seed": args.seed,
        "eval_seeds": args.eval_seeds,
        "checkpoints": args.checkpoints,
        "feature_mode": args.feature_mode,
        "feature_names": best["feature_names"],
        "n_features": best["n_features"],
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "window_size": args.window_size,
        "device": args.device,
        "save_predictions": args.save_predictions,
        "decision_time": DECISION_TIME,
        "train_cutoffs": cutoffs[:-1],
        "val_cutoff": cutoffs[-1],
        "refit_cutoffs": cutoffs,
        "test_cutoff": DECISION_TIME,
        "n_pretrained_checkpoints": len(checkpoints),
        "n_completed_trials": len(completed),
        "n_failed_trials": n_failed,
        "best_trial": best,
        "final_checkpoint_path": best["checkpoint_path"],
        "final_model_params": final_params,
        "n_refit_samples": refit_trial.result["n_refit_samples"],
        "test_results": evaluations,
        "test_metrics": metrics,
    }

    save_json(save_dir / "results.json", results)

    print(f"Best checkpoint: {best['checkpoint_path']}")
    print(f"Best validation metrics: {best['val_metrics']}")
    print(f"Test metrics: {metrics}")
    print(f"Results saved to {save_dir}")

    return results


if __name__ == "__main__":
    from scripts.pretrained_sequence_model_lightgbm_adaptation import main

    main()
