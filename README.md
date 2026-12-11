# Self-Supervised Representation Learning for Financial Event Sequences

## Overview

This project implements and evaluates a pipeline for self-supervised pretraining and downstream adaptation of financial event encoders. The downstream task is to predict whether an entity will have a fraudulent transaction within the next 30 days, given its transaction history. Experiments are conducted on synthetic data under five levels of label availability: 1%, 5%, 10%, 50% and 100%.

The pipeline compares supervised LightGBM, XGBoost, GRU and Transformer models against GRU and Transformer encoders pretrained using InfoNCE, VICReg and cross-view behavioral statistics prediction. Pretrained encoders are adapted through linear probing, nonlinear classification heads, LoRA, full fine-tuning and the combination of learned embeddings with engineered tabular features.

The results indicate that limited label availability favors self-supervised pretraining. As more labeled data becomes available, its aggregate benefit diminishes. The results also highlight the importance of the downstream adaptation strategy, particularly parameter-efficient fine-tuning under limited supervision.

The experimental methodology, mathematical formulations, results and limitations are discussed in the accompanying technical report. The remainder of this README focuses on the engineering decisions and reproduction of the experiments.

## Engineering and scalability

### Memory-efficient data processing with HDF5

Financial transaction datasets may contain billions of events and exceed the available system memory. The data pipeline was designed to avoid loading the complete raw dataset into memory during sequential model training.

The default storage format is HDF5, with chunked datasets and LZF compression. Transactions are organized by entity and timestamp, and data is generated and written incrementally in batches. During data preparation, the row boundaries of each entity history and reference time are computed and stored alongside the events. This allows the dataset to retrieve a sequence directly by its row indices, without scanning the complete transaction table or repeatedly filtering a DataFrame.

During training, the sequential datasets load sample indices and preprocessing metadata into memory, while transaction attributes remain on disk. Only the slices required for the current sample are read. HDF5 file handles are opened lazily in each data-loading process, allowing the same dataset to be used with PyTorch DataLoader workers. Variable-length sequences are padded and masked at batch construction time.

```text
Transaction batches
        |
        v
Chunked HDF5 file (events, sample indices, metadata)
        |
        v
Indexed retrieval of entity histories on demand
        |
        v
PyTorch Dataset / DataLoader
        |
        v
Padded mini-batches -> sequence encoder
```

This design separates raw dataset size from the memory required to process a mini-batch and avoids duplicating the full event table across concurrent experiments. It also supports point-in-time sequence retrieval, since each sample is indexed by its entity and reference time.

The same storage format is used for supervised sequential training, self-supervised pretraining and downstream adaptation. Tabular models, in contrast, materialize their engineered feature matrices in memory. Sample indices, vocabularies, HDF5 caches and individual batches also consume memory, so the pipeline is not completely independent of dataset size. The implementation provides a basis for larger-scale training; production-scale throughput and memory usage have not been benchmarked.

Relevant implementation: [`src/data/generate_data.py`](src/data/generate_data.py), [`src/data/sequence_dataloader.py`](src/data/sequence_dataloader.py) and [`src/data/sequence_pretraining_dataloader.py`](src/data/sequence_pretraining_dataloader.py).

### Resource-aware parallel experiment orchestration

Hyperparameter optimization requires training many independent models. Executing these configurations sequentially can be inefficient, particularly when individual models do not fully utilize a GPU.

The project implements a custom [`TuningLauncher`](src/experiments/tuning_launcher.py) to schedule independent experiments across available computational resources. The launcher is used throughout the supervised, pretraining and adaptation stages.

Its main features are:

- Independent Python subprocesses for each trial, with isolated execution environments.
- Parallel execution across multiple GPUs, including multiple concurrent trials on a single GPU when memory permits.
- Monitoring of available system RAM and GPU VRAM using `psutil` and NVIDIA NVML, respectively.
- Resource-aware scheduling based on available memory, trial memory estimates, outstanding reservations and configurable safety margins.
- Dynamic adjustment of memory estimates and concurrency following memory-related failures, with bounded retries.
- CPU-only execution and configurable limits on concurrent processes. The experiment scripts also account for available CPU cores and DataLoader workers when configuring parallelism.

```text
                    Hyperparameter grid
                            |
                            v
                    TuningLauncher
                 (RAM / VRAM monitoring)
                    /       |       \
                   v        v        v
                 GPU 0    GPU 1    GPU 2
                 Trial A  Trial C  Trial E
                 Trial B  Trial D  Trial F
```

For example, to launch GRU pretraining trials across four GPUs, allowing up to 20 concurrent experiments in total:

```bash
python -m scripts.gru_model_pretraining \
    --device cuda --gpu-ids 0 1 2 3 \
    --max-processes 20 --verbose
```

`--max-processes` is an upper bound, not a fixed number of processes per GPU. The actual concurrency depends on resource availability. Each GPU trial is assigned to one device through `CUDA_VISIBLE_DEVICES`, and multiple trials may share that device.

This is **experiment-level parallelism**, not distributed training of an individual model. It is particularly useful for hyperparameter optimization, where independent trials can be scheduled without communication or synchronization between models.

The HDF5 data pipeline complements this approach: concurrent experiments read the same dataset from disk rather than each loading an independent copy of the full event table into RAM. For larger workloads, storage bandwidth and the memory required by each trial must still be considered.

## Environment setup

The execution scripts and resource-aware launcher target Linux. The experiments were developed using Python 3.13. CPU execution is supported; an NVIDIA GPU with a CUDA-enabled PyTorch installation is recommended for the full experimental grid.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install psutil nvidia-ml-py
```

`psutil` and `nvidia-ml-py` are runtime dependencies of the launcher. NVML is used for NVIDIA GPU monitoring; it is not required during CPU-only execution. For GPU execution, ensure that the NVIDIA driver and installed PyTorch build support CUDA.

The project uses the following directories by default:

| Directory | Contents |
|---|---|
| `data/` | Generated datasets and preprocessing metadata |
| `experiments/` | Trial configurations, checkpoints, metrics and training plots |
| `results/` | Consolidated evaluation results |

These paths can be configured through an optional `.env` file at the repository root:

```dotenv
DATA_DIR=data
EXPERIMENTS_DIR=experiments
RESULTS_DIR=results
```

Absolute paths can also be used, for example to store datasets and experiment artifacts on a larger filesystem. The defaults apply when no `.env` file is present.

## Reproducing the experiments

Execute the following five stages in order from the repository root. The commands use the default data, tuning, subset and pretraining seeds (0), and the default final evaluation seeds (0, 1, 2).

The examples use Bash. Define the following variables once in the current shell:

```bash
FRACTIONS=(1.0 0.5 0.1 0.05 0.01)
EVAL_SEEDS=(0 1 2)
RESOURCES=(--device cuda --gpu-ids 0 --max-processes 4)
```

Adjust `--gpu-ids` and `--max-processes` to match the available hardware. For CPU-only execution, replace the `RESOURCES` definition with:

```bash
RESOURCES=(--device cpu --max-processes 2)
```

The full grids are computationally expensive. For a faster end-to-end execution, see [Reducing computational cost](#reducing-computational-cost).

### 1. Generate the dataset

```bash
python -m scripts.generate_data --seed 0 --mode h5
```

The default configuration generates transactions for 2,000 entities over 240 days and stores the dataset at `data/seed_0/dataset.h5`.

This stage also constructs the supervised samples, point-in-time tabular features, unlabeled pretraining samples, sequence indices, categorical vocabularies and normalization statistics required by later stages.

The temporal protocol uses day 180 as the decision time. Unlabeled pretraining events are restricted to that date, supervised tuning uses reference times 60 and 90 for training and 120 for validation, and the final test set uses reference time 180. The final test labels are only fully mature on day 231. Reference time 150 is excluded from supervised learning because its labels are not fully available at the decision time.

The generation script also supports CSV output, but the subsequent experimental pipeline expects HDF5. Use `--mode h5` for reproduction.

### 2. Train supervised baselines

Train LightGBM and XGBoost on engineered tabular features:

```bash
for model in lightgbm xgboost; do
    python -m "scripts.${model}_model_tuning" \
        --data-fractions "${FRACTIONS[@]}" \
        --eval-seeds "${EVAL_SEEDS[@]}" \
        --max-processes 4 --verbose
done
```

Train GRU and Transformer models from random initialization:

```bash
for model in gru transformer; do
    python -m "scripts.${model}_model_tuning" \
        --data-fractions "${FRACTIONS[@]}" \
        --eval-seeds "${EVAL_SEEDS[@]}" \
        "${RESOURCES[@]}" --verbose
done
```

Each script automatically performs hyperparameter tuning for each labeling budget, selects the best configuration using validation Average Precision (AP), and retrains it on the combined training and validation sets using the specified evaluation seeds. The final models are evaluated on the held-out temporal test set.

Sequential model tuning is hierarchical: architecture and optimization hyperparameters are selected using complete histories, followed by a comparison with shorter sequence windows.

Outputs are stored under `experiments/tuning/`.

### 3. Pretrain neural models

```bash
for model in gru transformer; do
    python -m "scripts.${model}_model_pretraining" \
        "${RESOURCES[@]}" --verbose
done
```

The scripts pretrain both encoder architectures using the following objectives:

| Objective | Description |
|---|---|
| InfoNCE | Contrastive learning using paired subsequences of the same entity and in-batch negatives |
| VICReg | Consistency between paired subsequences with variance and covariance regularization |
| Behavioral statistics | Prediction of the statistical properties of one subsequence from another |

All pretraining experiments use the available unlabeled data, independently of the downstream labeling budgets. Each architecture evaluates 36 configurations, with 500 epochs per configuration and checkpoints saved every 100 epochs by default. The final checkpoint is also saved.

The checkpoints are reused across adaptation strategies and labeling budgets. There is no need to repeat pretraining for each downstream experiment.

Outputs are stored under `experiments/pretraining/`.

### 4. Adapt pretrained models

The adaptation script supports the following combinations for both GRU and Transformer:

| Method (`--method`) | Linear (`linear`) | MLP (`mlp`) | LightGBM (`lightgbm`) | XGBoost (`xgboost`) |
|---|:---:|:---:|:---:|:---:|
| Frozen (`frozen`) | Yes | Yes | Yes | Yes |
| LoRA (`lora`) | Yes | Yes | — | — |
| Full fine-tuning (`full`) | Yes | Yes | — | — |

For tree-based heads, the experiments combine frozen encoder embeddings with engineered tabular features (`--feature-mode features_and_embeddings`). An embeddings-only mode is also supported by the adaptation script but is not part of the reported comparison.

For example, to train a linear probe on frozen GRU representations:

```bash
python -m scripts.pretrained_model_adaptation \
    --model gru --method frozen --head linear \
    --data-fractions "${FRACTIONS[@]}" \
    --eval-seeds "${EVAL_SEEDS[@]}" \
    "${RESOURCES[@]}" --verbose
```

To reproduce all 16 architecture, adaptation and head combinations, run the following loop **instead of** the individual example:

```bash
for model in gru transformer; do
    for method in frozen lora full; do
        for head in linear mlp; do
            python -m scripts.pretrained_model_adaptation \
                --model "$model" --method "$method" --head "$head" \
                --data-fractions "${FRACTIONS[@]}" \
                --eval-seeds "${EVAL_SEEDS[@]}" \
                "${RESOURCES[@]}" --verbose
        done
    done

    for head in lightgbm xgboost; do
        python -m scripts.pretrained_model_adaptation \
            --model "$model" --method frozen --head "$head" \
            --feature-mode features_and_embeddings \
            --data-fractions "${FRACTIONS[@]}" \
            --eval-seeds "${EVAL_SEEDS[@]}" \
            "${RESOURCES[@]}" --verbose
    done
done
```

The script automatically discovers the completed pretraining trials and their checkpoints. For each labeling budget and adaptation strategy, it evaluates combinations of pretrained checkpoints and downstream hyperparameters. This jointly selects the encoder configuration, pretraining objective, checkpoint epoch and adaptation hyperparameters using validation AP.

The selected pipeline is retrained using the combined training and validation sets and evaluated with the same protocol as the supervised baselines. For tree-based adaptation, GPU execution is used for embedding extraction when requested; the tree heads use CPU training.

Outputs are stored under `experiments/adaptation/`.

### 5. Generate results

```bash
python -m scripts.evaluate_adaptation_results \
    --eval-seeds "${EVAL_SEEDS[@]}"
```

The evaluation script reads the saved experiment configurations, validation results and final evaluation metrics. It does not retrain models. By default, it collects experiments with data, tuning, subset and pretraining seeds equal to 0.

The following artifacts are generated in `results/` (or the directory configured through `RESULTS_DIR`):

| Artifact | Contents |
|---|---|
| `results.csv` | Selected configurations, pretrained checkpoint information, validation metrics, test metrics, and per-seed results |
| `evaluation.pdf` | Label-efficiency comparisons and a test AP heatmap covering the evaluated strategies |

The first page of `evaluation.pdf` compares the best validation-selected pretrained pipeline with the best supervised pipeline overall, the best supervised sequential model and the best supervised tabular model. The second page reports test AP by architecture and adaptation strategy.

The full reproduction evaluates 20 strategies across five labeling budgets, resulting in 100 summary rows when all experiments complete. The primary metric is Average Precision; AUROC, log loss and Brier score are also reported. Means and standard deviations are computed across final downstream refits, with the dataset, labeled subsets and pretraining seeds fixed.

## Execution configuration

The experiment scripts share a common command-line interface. Run any script with `--help` for its complete list of arguments.

| Argument | Applies to | Description |
|---|---|---|
| `--device` | Sequential training, pretraining, adaptation | `cpu`, `cuda` or `auto` |
| `--gpu-ids` | GPU execution | Physical NVIDIA GPU IDs available to the launcher |
| `--max-processes` | All training stages | Maximum number of concurrent trials |
| `--data-fractions` | Supervised training, adaptation | Label fractions to evaluate; default is `1.0` |
| `--epochs` | Sequential training, pretraining, adaptation | Maximum neural training epochs; default 100 supervised/adaptation, 500 pretraining |
| `--patience` | Supervised sequential training, neural adaptation | Early-stopping patience; default 10 |
| `--save-interval` | Pretraining | Checkpoint frequency in epochs; default 100 |
| `--batch-size` | Sequential training, pretraining, adaptation | Mini-batch size; default 64 supervised/adaptation, 128 pretraining |
| `--num-workers` | Sequential training, pretraining, adaptation | Number of DataLoader workers; default 0 |
| `--eval-seeds` | Supervised training, adaptation, results generation | Final refit seeds; default `0 1 2` |
| `--data-seed` | All experiment stages | Seed identifying the generated dataset; default 0 |
| `--seed` | All experiment stages | Tuning or pretraining random seed; default 0 |
| `--subset-seed` | Supervised training, adaptation, results generation | Labeled subset selection seed; default 0 |
| `--pretraining-seed` | Adaptation, results generation | Seed identifying the pretrained checkpoints; default 0 |
| `--verbose` | Training stages | Display launcher progress |

The standalone tabular tuning scripts run on CPU and do not accept `--device` or `--gpu-ids`. When running under a GPU allocation system, provide the allocated physical GPU IDs explicitly; the launcher manages device visibility for its subprocesses.

## Reducing computational cost

### Hyperparameter grids

The full experimental pipeline evaluates a large number of configurations, particularly during downstream adaptation, where every available pretrained checkpoint is combined with the corresponding downstream hyperparameter grid. The grids can be reduced directly in the experiment scripts without changing the implementation or the evaluation protocol.

| Stage | File(s) | Parameters to reduce |
|---|---|---|
| Tabular baselines | `scripts/lightgbm_model_tuning.py`, `scripts/xgboost_model_tuning.py` | `GRID`, optionally `FIXED_PARAMS` |
| Sequential baselines | `scripts/gru_model_tuning.py`, `scripts/transformer_model_tuning.py` | `GRID`, `WINDOW_SIZES` |
| Pretraining | `scripts/gru_model_pretraining.py`, `scripts/transformer_model_pretraining.py` | `GRID` |
| Neural adaptation | `scripts/pretrained_model_adaptation.py` | `GRID` |
| Tree-based adaptation | Tabular baseline scripts above | Their `GRID` and `FIXED_PARAMS` are reused |

## Repository structure

```text
.
├── scripts/
│   ├── generate_data.py
│   ├── lightgbm_model_tuning.py
│   ├── xgboost_model_tuning.py
│   ├── gru_model_tuning.py
│   ├── transformer_model_tuning.py
│   ├── gru_model_pretraining.py
│   ├── transformer_model_pretraining.py
│   ├── pretrained_model_adaptation.py
│   ├── evaluate_adaptation_results.py
│   └── utils.py
├── src/
│   ├── config.py             # Paths, dataset and experimental protocol
│   ├── data/                 # HDF5 generation, preprocessing and data loading
│   ├── models/               # Tabular models, sequence encoders and adaptation
│   ├── trainers/             # Training loops and self-supervised objectives
│   └── experiments/          # Experiment orchestration and resource-aware launcher
├── data/                     # Generated datasets (runtime)
├── experiments/              # Trial artifacts and checkpoints (runtime)
├── results/                  # Aggregated metrics and visualizations
└── requirements.txt
```

## AI assistance

ChatGPT was used as a development assistant for implementation, code review, debugging, experimental analysis and documentation.
