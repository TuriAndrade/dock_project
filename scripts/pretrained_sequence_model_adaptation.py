"""Shared downstream adaptation grid for pretrained sequence models."""

import argparse
import hashlib
import json
import os
from dataclasses import replace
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
    PRETRAINING_DIR,
    ADAPTATION_DIR,
)
from src.trainers import save_loss_plots
from src.tuning import (
    eligible_cutoffs,
    Trial,
    TuningLauncher,
    PretrainedSequenceAdaptation,
    pretrained_sequence_adaptation_save_json as save_json,
)
from src.models import GRUModel, TransformerModel

MODELS = {
    "gru": GRUModel,
    "transformer": TransformerModel,
}

GRID = {
    "lr": [3e-4, 1e-3],
    "dropout": [0.1, 0.3],
}

METHODS = ("frozen", "lora", "full")
HEADS = ("linear", "mlp")


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)

    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretraining-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretraining-dir", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    parser.add_argument("--checkpoints", choices=("last", "all"), default="last")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--heads", nargs="+", choices=HEADS, default=HEADS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--max-processes", type=int, default=50)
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
            args.num_workers,
            args.patience,
            args.seed,
            args.data_seed,
            args.pretraining_seed,
            *args.eval_seeds,
        )
        < 0
    ):
        parser.error("Workers, patience and seeds must be nonnegative.")

    for values in (args.eval_seeds, args.methods, args.heads):
        if len(set(values)) != len(values):
            parser.error("Seeds, methods and heads must be unique.")

    if args.gpu_ids is not None and (
        min(args.gpu_ids) < 0 or len(set(args.gpu_ids)) != len(args.gpu_ids)
    ):
        parser.error("--gpu-ids must contain unique nonnegative indices.")

    if args.gpu_ids is None and "CUDA_VISIBLE_DEVICES" in os.environ:
        parser.error("Specify allocated physical GPU indices using --gpu-ids.")

    args.data_dir = args.data_dir.resolve()

    return args


def discover_checkpoints(pretraining_dir, mode):
    """Discover checkpoints belonging to completed pretraining trials."""

    pretraining_dir = Path(pretraining_dir)

    if not pretraining_dir.is_dir():
        raise FileNotFoundError(pretraining_dir)

    trial_dirs = sorted(
        (
            path
            for path in pretraining_dir.glob("trial_*")
            if path.is_dir() and path.name.removeprefix("trial_").isdigit()
        ),
        key=lambda path: int(path.name.removeprefix("trial_")),
    )

    checkpoints = []
    incomplete = 0

    for trial_dir in trial_dirs:
        results_path = trial_dir / "results.json"

        if not results_path.is_file():
            incomplete += 1
            continue

        results = json.loads(results_path.read_text(encoding="utf-8"))

        entries = results["checkpoints"]
        final_epoch = results["epochs_trained"]

        last = [entry for entry in entries if entry["last"]]

        if len(last) != 1 or last[0]["epoch"] != final_epoch:
            raise ValueError(f"Invalid checkpoint manifest in {trial_dir}.")

        # Deduplicate the numbered and final checkpoints.
        selected = {}

        if mode == "all":
            selected.update(
                {entry["epoch"]: entry for entry in entries if not entry["last"]}
            )

        selected[final_epoch] = last[0]

        for epoch, entry in sorted(selected.items()):
            # Resolve relative to the current trial directory.
            # This also supports relocated pretraining directories.
            path = trial_dir / Path(entry["path"]).name

            if not path.is_file():
                raise FileNotFoundError(path)

            checkpoints.append((path.resolve(), epoch))

    if not checkpoints:
        raise RuntimeError("No completed pretraining checkpoints found.")

    if incomplete:
        print(f"Incomplete pretraining trials skipped: {incomplete}")

    return checkpoints


def adaptation_grid(methods, heads):
    for method, head, lr in product(methods, heads, GRID["lr"]):
        dropouts = (
            [None] if method == "frozen" and head == "linear" else GRID["dropout"]
        )

        for dropout in dropouts:
            adaptation_params = {"method": method}

            if method == "lora":
                adaptation_params.update(
                    rank=4,
                    alpha=4,
                )

            head_params = {"type": head}

            if head == "mlp":
                head_params["dropout"] = dropout

            yield {
                "adaptation_params": adaptation_params,
                "head_params": head_params,
                "dropout": (None if method == "frozen" else dropout),
                "lr": lr,
            }


def select_best(results):
    return max(
        results,
        key=lambda r: (
            r["val_metrics"]["ap"],
            -r["val_loss"],
        ),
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


def main():
    args = arguments()

    model_name = args.model
    model_cls = MODELS[model_name]

    pretraining_dir = (
        args.pretraining_dir
        or PRETRAINING_DIR
        / model_name
        / f"data_seed_{args.data_seed}"
        / f"seed_{args.pretraining_seed}"
    ).resolve()

    save_dir = (
        args.save_dir
        or ADAPTATION_DIR
        / model_name
        / f"data_seed_{args.data_seed}"
        / f"pretraining_seed_{args.pretraining_seed}"
        / f"tuning_seed_{args.seed}"
        / f"checkpoints_{args.checkpoints}"
    ).resolve()

    if save_dir == pretraining_dir or pretraining_dir in save_dir.parents:
        raise ValueError("Adaptation and pretraining directories must be separate.")

    checkpoints = discover_checkpoints(
        pretraining_dir,
        args.checkpoints,
    )

    save_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = save_dir / "cache"
    cache_dir.mkdir(exist_ok=True)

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
        model_cls=model_cls,
        seed=args.seed,
        data_seed=args.data_seed,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        data_params={"window_size": None},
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

    experiments = []
    trial_rows = []
    pending = []

    # Construct the full adaptation grid.
    for checkpoint_path, checkpoint_epoch in checkpoints:
        for params in adaptation_grid(args.methods, args.heads):
            trainer_params = {
                **fixed_trainer_params,
                "lr": params["lr"],
            }

            experiment = PretrainedSequenceAdaptation(
                **common,
                checkpoint_path=checkpoint_path,
                checkpoint_epoch=checkpoint_epoch,
                adaptation_params=params["adaptation_params"],
                head_params=params["head_params"],
                dropout=params["dropout"],
                trainer_params=trainer_params,
            )

            config = experiment.get_config()

            config_id = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode("utf-8")
            ).hexdigest()

            experiment.cache_path = cache_dir / f"{config_id}.json"

            if args.override:
                experiment.cache_path.unlink(missing_ok=True)

            cached = experiment.load_cached()

            experiments.append(experiment)

            row = {
                "trial": len(experiments),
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
                            fn=experiment.run,
                            estimated_vram=None,
                        ),
                    )
                )

    trials_path = save_dir / "trials.json"

    save_json(trials_path, trial_rows)

    print(f"Pretrained checkpoints: {len(checkpoints)}")
    print(f"Total adaptation trials: {len(experiments)}")
    print(f"Completed trials skipped: {len(experiments) - len(pending)}")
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

    # Select one overall best adaptation trial.
    best = select_best(completed)
    best_experiment = experiments[best["trial"] - 1]

    # Retain validation-only comparisons between modalities.
    best_by_modality = {}

    for method, head in product(args.methods, args.heads):
        candidates = [
            row
            for row in completed
            if row["config"]["adaptation_params"]["method"] == method
            and row["config"]["head_params"]["type"] == head
        ]

        if candidates:
            best_by_modality[f"{method}_{head}"] = select_best(candidates)

    save_loss_plots(
        best["history"],
        save_dir / "losses.pdf",
        title=f"{model_name.upper()} - Best Adaptation Trial",
    )

    # Refit from the original pretrained checkpoint.
    final_trainer_params = {
        **best_experiment.trainer_params,
        "epochs": best["best_iteration"],
        "patience": 0,
    }

    refit_trials = [
        Trial(
            fn=replace(
                best_experiment,
                seed=seed,
                trainer_params=final_trainer_params,
                cache_path=None,
            ).refit,
            kwargs={
                "save_dir": save_dir,
                "save_predictions": args.save_predictions,
            },
            estimated_vram=None,
        )
        for seed in args.eval_seeds
    ]

    _, failed = launch(refit_trials, args)

    save_json(
        save_dir / "refit_trials.json",
        [
            {
                "seed": seed,
                "attempts": trial.attempts,
                "status": ("completed" if trial.result is not None else "failed"),
                **(
                    trial.result
                    if trial.result is not None
                    else {"error": str(trial.error)}
                ),
            }
            for seed, trial in zip(args.eval_seeds, refit_trials)
        ],
    )

    if failed or any(t.result is None for t in refit_trials):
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

    results = {
        "model": model_name,
        "data_dir": str(args.data_dir),
        "data_seed": args.data_seed,
        "pretraining_dir": str(pretraining_dir),
        "pretraining_seed": args.pretraining_seed,
        "tuning_seed": args.seed,
        "eval_seeds": args.eval_seeds,
        "checkpoints": args.checkpoints,
        "methods": args.methods,
        "heads": args.heads,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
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
        "best_by_modality": best_by_modality,
        "final_model_params": best["model_params"],
        "final_adaptation_params": best_experiment.adaptation_params,
        "final_head_params": best_experiment.head_params,
        "final_trainer_params": final_trainer_params,
        "final_data_params": best_experiment.data_params,
        "n_refit_samples": evaluations[0]["n_refit_samples"],
        "test_results": evaluations,
        "test_metrics": metrics,
    }

    save_json(save_dir / "results.json", results)

    print(f"Best checkpoint: {best_experiment.checkpoint_path}")
    print(f"Best adaptation: {best_experiment.adaptation_params}")
    print(f"Best head: {best_experiment.head_params}")
    print(f"Best validation metrics: {best['val_metrics']}")
    print(f"Test metrics: {metrics}")
    print(f"Results saved to {save_dir}")

    return results


if __name__ == "__main__":
    main()
