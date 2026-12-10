"""Downstream adaptation of pretrained encoders at each labeling budget."""

import argparse
import json
from itertools import product
from functools import partial
from pathlib import Path

from src.config import DEFAULT_SEED, PRETRAINING_DIR, ADAPTATION_DIR
from src.models import GRUModel, TransformerModel, LightGBMModel, XGBoostModel
from src.experiments import PretrainedSequenceAdaptation, TabularTraining
from src.utils import file_signature
from scripts import lightgbm_model_tuning, xgboost_model_tuning
from scripts.utils import (
    add_common_arguments,
    add_sequence_arguments,
    parse_arguments,
    configure_resources,
    common_params,
    trainer_params,
    grid_search,
    experiment_config,
    run_supervised,
)

MODELS = {"gru": GRUModel, "transformer": TransformerModel}
TREE_HEADS = {
    "lightgbm": (
        LightGBMModel,
        lightgbm_model_tuning.GRID,
        lightgbm_model_tuning.FIXED_PARAMS,
    ),
    "xgboost": (
        XGBoostModel,
        xgboost_model_tuning.GRID,
        xgboost_model_tuning.FIXED_PARAMS,
    ),
}
GRID = {"lr": [3e-4, 1e-3], "dropout": [0.1]}
LORA_PARAMS = {"rank": 4, "alpha": 4}


def arguments():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_common_arguments(parser, max_processes=50)
    add_sequence_arguments(parser, device="auto")
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--method", choices=("frozen", "lora", "full"), required=True)
    parser.add_argument("--head", choices=("linear", "mlp", *TREE_HEADS), required=True)
    parser.add_argument("--pretraining-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretraining-dir", type=Path)
    parser.add_argument(
        "--feature-mode", choices=("embeddings", "features_and_embeddings")
    )
    parser.add_argument("--window-size", type=int)
    args = parse_arguments(parser)

    if args.head in TREE_HEADS:
        if args.method != "frozen":
            parser.error("Tree heads require --method frozen.")
        args.feature_mode = args.feature_mode or "features_and_embeddings"
    elif args.feature_mode is not None:
        parser.error("--feature-mode is only valid for tree heads.")
    if args.window_size is not None and args.window_size < 1:
        parser.error("Window size must be positive.")
    return args


def discover_checkpoints(pretraining_dir):
    manifest = json.loads((pretraining_dir / "results.json").read_text())
    checkpoints = []
    for trial in manifest["trials"]:
        if trial["status"] != "completed":
            continue
        directory = pretraining_dir / "trials" / trial["trial"]
        result = json.loads((directory / "results.json").read_text())
        entries = result["checkpoints"]
        last = [e for e in entries if e["last"]]
        if len(last) != 1 or last[0]["epoch"] != result["epochs_trained"]:
            raise ValueError(f"Invalid checkpoint manifest in {directory}.")
        selected = {e["epoch"]: e for e in entries if not e["last"]}
        selected[last[0]["epoch"]] = last[0]
        for epoch, entry in sorted(selected.items()):
            path = directory / Path(entry["path"]).name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
            checkpoints.append((path.resolve(), epoch))
    if not checkpoints:
        raise RuntimeError(
            f"No completed pretraining checkpoints in {pretraining_dir}."
        )
    return checkpoints


def adaptation_grid(args):
    if args.head in TREE_HEADS:
        _, grid, fixed = TREE_HEADS[args.head]
        for params in grid_search(grid):
            yield {"model_params": {**fixed, **params, "n_jobs": args.n_jobs}}
        return

    adaptation_params = {"method": args.method}
    if args.method == "lora":
        adaptation_params.update(LORA_PARAMS)
    dropouts = (
        [None] if args.method == "frozen" and args.head == "linear" else GRID["dropout"]
    )
    for lr, dropout in product(GRID["lr"], dropouts):
        head_params = {"type": args.head}
        if args.head == "mlp":
            head_params["dropout"] = dropout
        yield {
            "adaptation_params": adaptation_params,
            "head_params": head_params,
            "dropout": None if args.method == "frozen" else dropout,
            "trainer_params": {**trainer_params(args), "lr": lr},
        }


def build_experiments(args, save_dir, data_fraction, *, checkpoints):
    common = {
        **common_params(args, data_fraction),
        "data_params": {"window_size": args.window_size},
    }
    experiments = []
    for i, ((path, epoch), params) in enumerate(
        product(checkpoints, list(adaptation_grid(args)))
    ):
        kwargs = dict(
            **common, checkpoint_path=path, save_dir=save_dir / "trials" / f"trial_{i}"
        )
        if args.head in TREE_HEADS:
            experiment = TabularTraining(
                model_cls=TREE_HEADS[args.head][0],
                feature_mode=args.feature_mode,
                device="cuda:0" if args.device == "cuda" else "cpu",
                **kwargs,
                **params,
            )
        else:
            experiment = PretrainedSequenceAdaptation(
                model_cls=MODELS[args.model],
                checkpoint_epoch=epoch,
                **kwargs,
                **params,
            )
        experiments.append(experiment)
    return experiments


def main():
    args = arguments()
    threads = configure_resources(args)
    if args.head in TREE_HEADS:
        args.n_jobs = threads
    pretraining_dir = (
        args.pretraining_dir
        or PRETRAINING_DIR
        / args.model
        / f"data_seed_{args.data_seed}"
        / f"seed_{args.pretraining_seed}"
    ).resolve()
    args.pretraining_dir = pretraining_dir
    pretraining_config = json.loads((pretraining_dir / "config.json").read_text())
    source = pretraining_config["arguments"]
    if (
        pretraining_config["model"] != args.model
        or source["data_seed"] != args.data_seed
        or source["seed"] != args.pretraining_seed
        or pretraining_config["data_fraction"] != 1.0
    ):
        raise ValueError("Pretraining configuration mismatch.")
    checkpoints = discover_checkpoints(pretraining_dir)

    save_dir = (
        ADAPTATION_DIR
        / args.model
        / f"data_seed_{args.data_seed}"
        / f"pretraining_seed_{args.pretraining_seed}"
        / f"tuning_seed_{args.seed}"
        / args.method
        / args.head
    )
    if args.feature_mode is not None:
        save_dir /= args.feature_mode
    save_dir = (args.save_dir or save_dir / f"subset_seed_{args.subset_seed}").resolve()
    if (
        save_dir == pretraining_dir
        or save_dir in pretraining_dir.parents
        or pretraining_dir in save_dir.parents
    ):
        raise ValueError("Adaptation and pretraining directories must be separate.")
    config = experiment_config(
        args,
        model=args.model,
        method=args.method,
        head=args.head,
        configurations=list(adaptation_grid(args)),
        checkpoints=[
            {"epoch": epoch, **file_signature(path)} for path, epoch in checkpoints
        ],
    )
    return run_supervised(
        args, save_dir, partial(build_experiments, checkpoints=checkpoints), config
    )


if __name__ == "__main__":
    main()
