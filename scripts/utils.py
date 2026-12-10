"""Shared command-line arguments and experiment orchestration."""

import argparse
import json
import os
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from src.config import (
    DATA_DIR,
    TUNING_DIR,
    PRETRAINING_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_EVAL_SEEDS,
    DEFAULT_DATA_FRACTION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
)
from src.experiments import (
    SequenceTraining,
    TabularTraining,
    SequencePretraining,
    TuningLauncher,
    Trial,
)
from src.trainers import InfoNCELoss, VICRegLoss, BehaviorStatisticsLoss
from src.utils import save_json, eligible_cutoffs


EMBEDDER_PARAMS = {
    "categorical_dims": {"mcc": 16, "merchant": 16, "channel": 4},
    "continuous_dim": 16,
}
OBJECTIVES = {
    "infonce": (InfoNCELoss, {"temperature": 0.1}),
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


def add_common_arguments(parser, *, supervised=True, max_processes=25):
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-processes", type=int, default=max_processes)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--override", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    if supervised:
        parser.add_argument(
            "--eval-seeds", nargs="+", type=int, default=DEFAULT_EVAL_SEEDS
        )
        parser.add_argument(
            "--data-fractions", nargs="+", type=float, default=[DEFAULT_DATA_FRACTION]
        )
        parser.add_argument("--subset-seed", type=int, default=DEFAULT_SEED)
        parser.add_argument("--save-predictions", action="store_true")


def add_sequence_arguments(parser, *, pretraining=False, device="cuda"):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=device)
    parser.add_argument("--gpu-ids", nargs="+", type=int)
    parser.add_argument(
        "--batch-size", type=int, default=128 if pretraining else DEFAULT_BATCH_SIZE
    )
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=500 if pretraining else 100)

    if pretraining:
        parser.add_argument("--save-interval", type=int, default=100)
    else:
        parser.add_argument("--patience", type=int, default=10)


def parse_arguments(parser):
    args = parser.parse_args()

    seeds = [args.data_seed, args.seed, *getattr(args, "eval_seeds", [])]
    seeds.extend(getattr(args, key, 0) for key in ("subset_seed", "pretraining_seed"))
    if min(seeds) < 0 or args.max_processes < 1:
        parser.error("Seeds must be nonnegative and max-processes positive.")

    if hasattr(args, "data_fractions"):
        fractions = args.data_fractions
        if any(not 0 < f <= 1 for f in fractions) or len(set(fractions)) != len(
            fractions
        ):
            parser.error("Data fractions must be unique and in (0, 1].")
        if len(set(args.eval_seeds)) != len(args.eval_seeds):
            parser.error("Evaluation seeds must be unique.")
        args.data_fractions = sorted(fractions, reverse=True)

    if hasattr(args, "device"):
        pretraining = hasattr(args, "save_interval")
        if (
            args.batch_size < (2 if pretraining else 1)
            or args.num_workers < 0
            or args.epochs < 1
            or getattr(args, "patience", 0) < 0
            or getattr(args, "save_interval", 1) < 1
        ):
            parser.error("Invalid training or DataLoader parameters.")
        if args.gpu_ids is not None and (
            min(args.gpu_ids) < 0 or len(set(args.gpu_ids)) != len(args.gpu_ids)
        ):
            parser.error("GPU IDs must be unique and nonnegative.")
        if args.device == "auto":
            args.device = "cuda" if args.gpu_ids or torch.cuda.is_available() else "cpu"
        if args.device == "cpu" and args.gpu_ids is not None:
            parser.error("GPU IDs cannot be used with CPU execution.")
        if args.device == "cuda" and args.gpu_ids is None:
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                parser.error("Specify allocated physical GPUs using --gpu-ids.")
            if not torch.cuda.is_available():
                parser.error("CUDA unavailable; use --device cpu.")

    args.data_dir = args.data_dir.resolve()
    return args


def grid_search(grid):
    for values in product(*grid.values()):
        yield dict(zip(grid, values))


def configure_resources(args):
    n_cpus = len(os.sched_getaffinity(0))
    workers = getattr(args, "num_workers", 0)
    args.max_processes = min(args.max_processes, max(1, n_cpus // (workers + 1)))
    threads = min(4, max(1, n_cpus // args.max_processes - workers))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    return threads


def common_params(args, data_fraction=None):
    params = dict(seed=args.seed, data_seed=args.data_seed, data_dir=args.data_dir)
    if data_fraction is not None:
        params.update(data_fraction=data_fraction, subset_seed=args.subset_seed)
    if hasattr(args, "batch_size"):
        params.update(batch_size=args.batch_size, num_workers=args.num_workers)
    return params


def trainer_params(args, *, pretraining=False):
    params = dict(
        device="cuda:0" if args.device == "cuda" else "cpu",
        epochs=args.epochs,
        lr_schedule="cosine" if pretraining else "constant",
        verbose=False,
    )
    if not pretraining:
        params["patience"] = args.patience
    return params


def supervised_dir(args, model):
    return (
        args.save_dir
        or TUNING_DIR
        / model
        / f"data_seed_{args.data_seed}"
        / f"tuning_seed_{args.seed}"
        / f"subset_seed_{args.subset_seed}"
    ).resolve()


def experiment_config(args, **settings):
    runtime = {"save_dir", "override", "verbose", "max_processes", "gpu_ids"}
    config = {
        **settings,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key not in runtime
        },
        "decision_time": DECISION_TIME,
    }
    if hasattr(args, "data_fractions"):
        cutoffs = eligible_cutoffs()
        config.update(
            train_cutoffs=cutoffs[:-1],
            val_cutoff=cutoffs[-1],
            refit_cutoffs=cutoffs,
            test_cutoff=DECISION_TIME,
        )
    return config


def prepare_experiment(save_dir, config, override=False):
    save_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(config, allow_nan=False))
    path = save_dir / "config.json"
    results_path = save_dir / "results.json"
    if not override:
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError(
                f"Configuration mismatch in {save_dir}. Use --override or another directory."
            )
        if not path.exists() and results_path.exists():
            raise ValueError(f"Results without configuration in {save_dir}.")
    results_path.unlink(missing_ok=True)
    save_json(path, config)


def launch(experiments, args, *, best_iteration=None):
    gpu = getattr(args, "device", "cpu") == "cuda"
    kwargs = {"override": args.override}
    if best_iteration is not None:
        kwargs.update(
            best_iteration=best_iteration, save_predictions=args.save_predictions
        )
    trials = [
        Trial(
            fn=e.run if best_iteration is None else e.refit,
            kwargs=dict(kwargs),
            estimated_vram=None if gpu else 0,
        )
        for e in experiments
    ]
    if trials:
        TuningLauncher(
            trials,
            gpu_ids=args.gpu_ids if gpu else [],
            max_processes=args.max_processes,
            initial_ram=(2 if gpu else 1) << 30,
            initial_vram=2 << 30,
            interval=1,
            memory_tolerance=0.05,
            max_retries=1,
            verbose=args.verbose,
        ).run()
    return list(zip(experiments, trials))


def trial_row(experiment, trial):
    result = trial.result
    row = {
        "trial": experiment.save_dir.name,
        "save_dir": str(experiment.save_dir),
        "config_path": str(experiment.save_dir / "config.json"),
        "seed": experiment.seed,
        "status": "completed" if result is not None else "failed",
        "attempts": trial.attempts,
    }
    if result is None:
        row["error"] = trial.error
    else:
        row["results_path"] = str(experiment.save_dir / "results.json")
        for key in (
            "val_loss",
            "val_metrics",
            "best_iteration",
            "epochs_trained",
            "metrics",
            "checkpoint_path",
            "pretrained_checkpoint_path",
            "checkpoint_epoch",
        ):
            if key in result:
                row[key] = result[key]
    return row


def select_best(completed):
    experiment, trial = max(
        completed,
        key=lambda pair: (
            pair[1].result["val_metrics"]["ap"],
            -pair[1].result["val_loss"],
        ),
    )
    return experiment, trial.result


def refit_best(experiment, result, args, save_dir):
    experiments = [
        replace(experiment, seed=seed, save_dir=save_dir / "refit" / f"seed_{seed}")
        for seed in args.eval_seeds
    ]
    return launch(experiments, args, best_iteration=result["best_iteration"])


def aggregate_metrics(results):
    metrics = {}
    for key in results[0]["metrics"]:
        values = [r["metrics"][key] for r in results]
        metrics[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return metrics


def run_fraction(experiments, args, save_dir, window_sizes=()):
    first = launch(experiments, args)
    rows = [dict(trial_row(e, t), round=1) for e, t in first]
    result = {"status": "failed", "trials": rows}
    if not first or any(t.result is None for _, t in first):
        return result

    candidates = first
    if window_sizes:
        best, _ = select_best(first)
        second = launch(
            [
                replace(
                    best,
                    data_params={**best.data_params, "window_size": size},
                    save_dir=save_dir / "trials" / f"trial_{len(first) + i}",
                )
                for i, size in enumerate(s for s in window_sizes if s is not None)
            ],
            args,
        )
        rows.extend(dict(trial_row(e, t), round=2) for e, t in second)
        if any(t.result is None for _, t in second):
            return result
        candidates = first + second

    best, best_result = select_best(candidates)
    result["best"] = next(trial_row(e, t) for e, t in candidates if e is best)
    result["best"].update(
        {
            key: best_result[key]
            for key in (
                "model_params",
                "trainer_params",
                "data_params",
                "adaptation_params",
                "head_params",
                "dropout",
                "feature_mode",
            )
            if key in best_result
        }
    )
    refits = refit_best(best, best_result, args, save_dir)
    result["refit"] = [trial_row(e, t) for e, t in refits]
    if all(t.result is not None for _, t in refits):
        result.update(
            status="completed", metrics=aggregate_metrics([t.result for _, t in refits])
        )
    return result


def run_supervised(args, save_dir, build_experiments, config, *, window_sizes=()):
    prepare_experiment(save_dir, config, args.override)
    results = {"status": "running", "fractions": {}}

    for fraction in args.data_fractions:
        key = str(fraction)
        directory = save_dir / f"data_fraction_{key}"
        prepare_experiment(
            directory, {**config, "data_fraction": fraction}, args.override
        )
        result = run_fraction(
            build_experiments(args, directory, fraction), args, directory, window_sizes
        )
        save_json(directory / "results.json", result)
        results["fractions"][key] = {
            "results_path": str(directory / "results.json"),
            **{k: result[k] for k in ("status", "best", "metrics") if k in result},
        }
        save_json(save_dir / "results.json", results)
        print(f"Fraction {key}: {result.get('metrics', result['status'])}")

    success = all(r["status"] == "completed" for r in results["fractions"].values())
    results["status"] = "completed" if success else "failed"
    save_json(save_dir / "results.json", results)
    if not success:
        raise RuntimeError(f"Some experiments failed. See {save_dir / 'results.json'}.")
    return results


def run_sequence_tuning(model, model_cls, grid, fixed_params, window_sizes):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_common_arguments(parser)
    add_sequence_arguments(parser)
    args = parse_arguments(parser)
    configure_resources(args)
    fixed_model = {**EMBEDDER_PARAMS, **fixed_params}
    fixed_trainer = trainer_params(args)

    def build_experiments(args, save_dir, fraction):
        return [
            SequenceTraining(
                model_cls=model_cls,
                model_params={
                    **fixed_model,
                    **{k: v for k, v in p.items() if k != "lr"},
                },
                trainer_params={**fixed_trainer, "lr": p["lr"]},
                data_params={"window_size": None},
                save_dir=save_dir / "trials" / f"trial_{i}",
                **common_params(args, fraction),
            )
            for i, p in enumerate(grid_search(grid))
        ]

    config = experiment_config(
        args,
        model=model,
        grid=grid,
        model_params=fixed_model,
        trainer_params=fixed_trainer,
        window_sizes=window_sizes,
    )
    return run_supervised(
        args,
        supervised_dir(args, model),
        build_experiments,
        config,
        window_sizes=window_sizes,
    )


def run_tabular_tuning(model, model_cls, grid, fixed_params):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_common_arguments(parser)
    args = parse_arguments(parser)
    args.n_jobs = configure_resources(args)
    fixed_model = {**fixed_params, "n_jobs": args.n_jobs}

    def build_experiments(args, save_dir, fraction):
        return [
            TabularTraining(
                model_cls=model_cls,
                model_params={**fixed_model, **p},
                save_dir=save_dir / "trials" / f"trial_{i}",
                **common_params(args, fraction),
            )
            for i, p in enumerate(grid_search(grid))
        ]

    config = experiment_config(
        args, model=model, grid=grid, model_params=fixed_model, feature_mode="features"
    )
    return run_supervised(args, supervised_dir(args, model), build_experiments, config)


def run_pretraining(model, model_cls, grid, fixed_params):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_common_arguments(parser, supervised=False, max_processes=25)
    add_sequence_arguments(parser, pretraining=True)
    args = parse_arguments(parser)
    configure_resources(args)
    save_dir = (
        args.save_dir
        or PRETRAINING_DIR / model / f"data_seed_{args.data_seed}" / f"seed_{args.seed}"
    ).resolve()
    fixed_model = {**EMBEDDER_PARAMS, "dropout": 0.1, **fixed_params}
    fixed_trainer = trainer_params(args, pretraining=True)
    projector_params = {"hidden_dim": 128, "output_dim": 64}
    data_params = {"view_size": 30, "min_view_size": 8}
    config = experiment_config(
        args,
        model=model,
        grid=grid,
        model_params=fixed_model,
        trainer_params=fixed_trainer,
        projector_params=projector_params,
        data_params=data_params,
        data_fraction=1.0,
        objectives={
            key: {"class": cls.__name__, "params": params}
            for key, (cls, params) in OBJECTIVES.items()
        },
    )
    prepare_experiment(save_dir, config, args.override)
    experiments = [
        SequencePretraining(
            model_cls=model_cls,
            objective_cls=OBJECTIVES[p["objective"]][0],
            model_params={
                **fixed_model,
                **{k: v for k, v in p.items() if k not in ("lr", "objective")},
            },
            projector_params=projector_params,
            objective_params=OBJECTIVES[p["objective"]][1],
            trainer_params={**fixed_trainer, "lr": p["lr"]},
            data_params=data_params,
            save_dir=save_dir / "trials" / f"trial_{i}",
            save_interval=args.save_interval,
            data_fraction=1.0,
            **common_params(args),
        )
        for i, p in enumerate(grid_search(grid))
    ]
    runs = launch(experiments, args)
    success = bool(runs) and all(t.result is not None for _, t in runs)
    results = {
        "status": "completed" if success else "failed",
        "trials": [trial_row(e, t) for e, t in runs],
    }
    save_json(save_dir / "results.json", results)
    if not success:
        raise RuntimeError(
            f"Some pretraining trials failed. See {save_dir / 'results.json'}."
        )
    return results
