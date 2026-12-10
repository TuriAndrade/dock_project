"""Summarize saved experiments and generate a two-page evaluation PDF."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from src.config import EXPERIMENTS_DIR, RESULTS_DIR, DATA_FRACTIONS, DEFAULT_EVAL_SEEDS

ARCHS = ("gru", "transformer")
TREES = ("lightgbm", "xgboost")
OBJECTIVES = {
    "InfoNCELoss": "InfoNCE",
    "VICRegLoss": "VICReg",
    "BehaviorStatisticsLoss": "Statistics",
}
X = sorted(DATA_FRACTIONS)
ADAPTATIONS = [
    ("frozen", "linear", "embeddings", "Frozen / Linear"),
    ("frozen", "mlp", "embeddings", "Frozen / MLP"),
    ("lora", "linear", "embeddings", "LoRA / Linear"),
    ("lora", "mlp", "embeddings", "LoRA / MLP"),
    ("full", "linear", "embeddings", "Full FT / Linear"),
    ("full", "mlp", "embeddings", "Full FT / MLP"),
    ("frozen", "lightgbm", "features_and_embeddings", "Frozen / LightGBM (F+E)"),
    ("frozen", "xgboost", "features_and_embeddings", "Frozen / XGBoost (F+E)"),
]


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


@lru_cache(None)
def pretraining_config(root, checkpoint, arch, data_seed, seed):
    if not checkpoint:
        return {}
    trial = Path(checkpoint).parent
    return read(trial / "config.json") or read(
        root
        / "pretraining"
        / arch
        / f"data_seed_{data_seed}"
        / f"seed_{seed}"
        / "trials"
        / trial.name
        / "config.json"
    )


def collect(root, args):
    rows = []
    for source in ("tuning", "adaptation"):
        for path in sorted((root / source).rglob("data_fraction_*/config.json")):
            c = read(path)
            a = c["arguments"]
            adapted = source == "adaptation"
            if any(
                a[k] != getattr(args, k) for k in ("data_seed", "seed", "subset_seed")
            ):
                continue
            if adapted and a["pretraining_seed"] != args.pretraining_seed:
                continue
            arch = c["model"] if c["model"] in ARCHS else "none"
            method = (
                c["method"] if adapted else ("scratch" if arch in ARCHS else "tabular")
            )
            head = c["head"] if adapted else ("mlp" if arch in ARCHS else c["model"])
            mode = (
                a.get("feature_mode")
                or c.get("feature_mode")
                or ("features" if method == "tabular" else "embeddings")
            )
            if adapted and head in TREES and mode != "features_and_embeddings":
                continue
            base = dict(
                architecture=arch,
                method=method,
                head=head,
                feature_mode=mode,
                pretrained=adapted,
                data_fraction=float(c["data_fraction"]),
                data_seed=a["data_seed"],
                subset_seed=a["subset_seed"],
                tuning_seed=a["seed"],
                pretraining_seed=a.get("pretraining_seed") if adapted else None,
                experiment=str(path.parent.relative_to(root)),
            )
            manifest = read(path.parent / "results.json")

            def details(r):
                # Use the fraction's actual trial path, not a potentially stale absolute path.
                trial = (
                    read(path.parent / "trials" / r.get("trial", "") / "results.json")
                    if r.get("trial")
                    else {}
                )
                r = {**trial, **r}
                ck = r.get("pretrained_checkpoint_path") if adapted else None
                pc = pretraining_config(
                    root, ck, arch, a["data_seed"], a.get("pretraining_seed")
                )
                obj = r.get("pretraining_objective") or pc.get("objective")
                epoch = r.get("checkpoint_epoch")
                if ck and epoch is None:
                    stem = Path(ck).stem
                    epoch = (
                        int(stem.split("_")[-1])
                        if stem.startswith("checkpoint_epoch_")
                        else pc.get("trainer_params", {}).get("epochs")
                    )
                return dict(
                    objective=OBJECTIVES.get(obj, obj),
                    checkpoint=ck,
                    checkpoint_epoch=epoch,
                    trial=r.get("trial"),
                    val_loss=r.get("val_loss"),
                    **{f"val_{k}": v for k, v in r["val_metrics"].items()},
                    **{
                        k: json.dumps(r.get(k), sort_keys=True)
                        for k in (
                            "model_params",
                            "trainer_params",
                            "data_params",
                            "adaptation_params",
                            "head_params",
                        )
                    },
                    pretraining_config=json.dumps(pc, sort_keys=True),
                )

            # Use the recorded validation winner and refits, never select on test AP.
            best = manifest.get("best")
            if not best or "val_metrics" not in best:
                continue
            d = details(best)
            refits = []
            for entry in manifest.get("refit", []):
                if (
                    entry["status"] != "completed"
                    or entry["seed"] not in args.eval_seeds
                ):
                    continue
                r = read(
                    path.parent / "refit" / f"seed_{entry['seed']}" / "results.json"
                )
                if r.get("stage") == "refit" and "metrics" in r:
                    if (
                        adapted
                        and r.get("pretrained_checkpoint_path") != d["checkpoint"]
                    ):
                        raise ValueError(f"Refit checkpoint mismatch: {path.parent}")
                    refits.append(r)
            if not refits:
                continue
            metrics = pd.DataFrame([r["metrics"] for r in refits])
            row = dict(
                base,
                **d,
                split="test",
                cutoff=c["test_cutoff"],
                n_seeds=len(refits),
                seeds=",".join(str(r["seed"]) for r in refits),
            )
            for k in metrics:
                row.update(
                    {
                        f"{k}_mean": metrics[k].mean(),
                        f"{k}_std": metrics[k].std(ddof=0)
                        if len(refits) > 1
                        else np.nan,
                        f"{k}_by_seed": json.dumps(
                            dict(zip([r["seed"] for r in refits], metrics[k].tolist()))
                        ),
                    }
                )
            row.update(
                {
                    k: refits[0].get(k)
                    for k in (
                        "n_refit_samples",
                        "n_test_samples",
                        "n_parameters",
                        "n_trainable_parameters",
                    )
                }
            )
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No recorded validation-selected test refits found.")
    if df.duplicated(
        ["architecture", "method", "head", "feature_mode", "data_fraction"]
    ).any():
        raise ValueError(
            "Duplicate experiment configurations; check the selected seeds/directories."
        )
    return df


def winners(df):
    return (
        df.sort_values(
            ["val_ap", "val_loss", "experiment"],
            ascending=[False, True, True],
            na_position="last",
        )
        .drop_duplicates("data_fraction")
        .set_index("data_fraction")
        .reindex(X)
    )


def plot_report(df, path, expected):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#334155",
        }
    )
    test = df
    pre = test[test.pretrained]
    scratch = test[~test.pretrained]
    # Use a shared AP scale across all plots and heatmaps.
    lo = max(
        0,
        np.floor(
            min(df.ap_mean.min(), (test.ap_mean - test.ap_std.fillna(0)).min()) * 10
        )
        / 10,
    )
    hi = min(
        1,
        np.ceil(
            max(df.ap_mean.max(), (test.ap_mean + test.ap_std.fillna(0)).max()) * 10
        )
        / 10,
    )
    if hi <= lo:
        lo, hi = 0, 1

    def page(title, subtitle, footer, figsize=(14, 8)):
        fig = plt.figure(figsize=figsize)
        fig.text(
            0.055, 0.95, title, fontsize=24, weight="bold", color="#172033", va="top"
        )
        fig.text(0.055, 0.88, subtitle, fontsize=11, color="#475569", va="top")
        fig.text(0.055, 0.035, footer, fontsize=9, color="#475569", va="bottom")
        return fig

    def curve(ax, data, label, color, style, marker):
        d = winners(data)
        y, s = d.ap_mean.to_numpy(float), d.ap_std.to_numpy(float)
        ax.plot(X, y, label=label, color=color, ls=style, marker=marker, lw=2.6, ms=6)
        ax.fill_between(X, y - s, y + s, color=color, alpha=0.13, lw=0)
        for x, v, n in zip(X, y, d.n_seeds):
            if np.isfinite(v) and n < expected:
                ax.annotate(
                    f"n={int(n)}",
                    (x, v),
                    xytext=(0, 7),
                    textcoords="offset points",
                    fontsize=8,
                    ha="center",
                    color=color,
                )

    def heatmap(ax, groups):
        selected = [winners(d) for _, d in groups]
        z = np.array([d.ap_mean.to_numpy(float) for d in selected])
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#F1F5F9")
        im = ax.imshow(z, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        ax.set(
            xticks=range(len(X)),
            xticklabels=[f"{x:.0%}" for x in X],
            yticks=range(len(groups)),
            yticklabels=[label for label, _ in groups],
        )
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j, row in enumerate(z):
            for i, v in enumerate(row):
                text = "—" if not np.isfinite(v) else f"{v:.3f}"
                color = (
                    "white"
                    if np.isfinite(v) and (v - lo) / (hi - lo) > 0.58
                    else "#172033"
                )
                best = np.isfinite(v) and v == np.nanmax(z[:, i])
                ax.text(
                    i,
                    j,
                    text,
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=13,
                    weight="bold" if best else "normal",
                )
                if best:
                    ax.add_patch(
                        plt.Rectangle(
                            (i - 0.46, j - 0.44),
                            0.92,
                            0.88,
                            fill=False,
                            ec=color,
                            lw=1.2,
                        )
                    )
        ax.set_xticks(np.arange(-0.5, len(X), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(groups), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.8)
        ax.tick_params(which="minor", length=0)
        return im

    def save(fig):
        pdf.savefig(fig)
        plt.close(fig)

    with PdfPages(path) as pdf:
        fig = page(
            "01  /  Pretraining and label efficiency",
            "Best validation-selected pipeline in each family and labeling budget",
            f"Test AP, mean ± SD across downstream seeds (target n={expected}). Pretrained includes neural heads and tree heads using F+E.",
        )
        axes = fig.subplots(1, 3, sharey=True)
        for ax, (title, data) in zip(
            axes,
            [
                ("Scratch overall", scratch),
                ("Scratch neural", scratch[scratch.method == "scratch"]),
                ("Scratch tabular", scratch[scratch.method == "tabular"]),
            ],
        ):
            curve(ax, pre, "Best pretrained", "#0072B2", "-", "o")
            curve(ax, data, "Best " + title.lower(), "#64748B", "--", "s")
            ax.set_title(title, loc="left", fontsize=14, weight="bold")
            ax.set(
                xscale="log",
                xticks=X,
                xticklabels=[f"{x:.0%}" for x in X],
                ylim=(lo, hi),
                xlabel="Labeled fraction",
            )
            ax.minorticks_off()
            ax.grid(axis="y", color="#E2E8F0")
            ax.set_axisbelow(True)
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                frameon=False,
                fontsize=10,
            )
        axes[0].set_ylabel("Test Average Precision")
        fig.subplots_adjust(left=0.08, right=0.97, bottom=0.24, top=0.77, wspace=0.19)
        save(fig)

        fig = page(
            "02  /  Test AP by strategy",
            "All architectures, adaptation methods and baselines; SSL objective selected on validation AP",
            "F+E = tabular features + embeddings. Mean test AP. Outlines mark highest observed test AP, not validation-selected family winners. — = missing.",
            figsize=(14, 11),
        )
        groups = [
            (f"{a} / Scratch", scratch[scratch.architecture == a.lower()])
            for a in ("GRU", "Transformer")
        ]
        groups += [
            (f"{h} / Scratch", scratch[scratch["head"] == h.lower()])
            for h in ("LightGBM", "XGBoost")
        ]
        for tree in (False, True):
            for a in ("GRU", "Transformer"):
                for m, h, mode, label in ADAPTATIONS:
                    if (h in TREES) == tree:
                        groups.append(
                            (
                                f"{a} / {label}",
                                pre[
                                    (pre.architecture == a.lower())
                                    & (pre.method == m)
                                    & (pre["head"] == h)
                                    & (pre.feature_mode == mode)
                                ],
                            )
                        )
        ax = fig.add_axes([0.30, 0.09, 0.59, 0.74])
        im = heatmap(ax, groups)
        for y in (3.5, 9.5, 15.5):
            ax.axhline(y, color="white", lw=4)
        fig.colorbar(im, cax=fig.add_axes([0.92, 0.09, 0.015, 0.74]), label="Test AP")
        save(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR)
    for name in ("data-seed", "seed", "subset-seed", "pretraining-seed"):
        p.add_argument(f"--{name}", type=int, default=0)
    p.add_argument("--eval-seeds", nargs="+", type=int, default=DEFAULT_EVAL_SEEDS)
    args = p.parse_args()
    root = args.experiments_dir.resolve()
    out = RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    df = collect(root, args)
    df.to_csv(out / "results.csv", index=False)
    plot_report(df, out / "evaluation.pdf", len(set(args.eval_seeds)))
    print(f"Saved {len(df)} summary rows and evaluation.pdf to {out}")


if __name__ == "__main__":
    main()
