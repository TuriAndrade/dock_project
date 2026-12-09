"""Independent self-supervised sequence pretraining experiments."""

import json
from dataclasses import dataclass
from pathlib import Path

from torch import nn

from ..config import (
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_NUM_WORKERS,
)
from ..data import EventPreprocessor, get_h5_path, SequencePretrainingDataset
from ..models import SequenceModel, ProjectionHead
from ..trainers import (
    SequencePretrainer,
    SequencePretrainerConfig,
    save_loss_plots,
)
from .sequence_training import (
    build_sequence_model,
    seed_everything,
)


def _save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


@dataclass
class SequencePretraining:
    model_cls: type[SequenceModel]
    objective_cls: type[nn.Module]

    model_params: dict
    projector_params: dict
    objective_params: dict
    trainer_params: dict
    data_params: dict

    save_dir: Path

    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_SEED
    data_dir: Path = DATA_DIR

    batch_size: int = 128
    num_workers: int = DEFAULT_NUM_WORKERS

    save_interval: int = 20

    def get_config(self) -> dict:
        config = {
            "model": self.model_cls.__name__,
            "objective": self.objective_cls.__name__,
            "model_params": {
                **self.model_params,
                "output_dim": None,
            },
            "projector_params": dict(self.projector_params),
            "objective_params": dict(self.objective_params),
            "trainer_params": {
                **self.trainer_params,
                "verbose": False,
            },
            "data_params": dict(self.data_params),
            "seed": self.seed,
            "data_seed": self.data_seed,
            "data_dir": str(Path(self.data_dir).resolve()),
            "decision_time": DECISION_TIME,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "save_interval": self.save_interval,
        }

        # Normalize tuples and other JSON-compatible values.
        return json.loads(json.dumps(config, allow_nan=False))

    def prepare(self, override=False) -> dict | None:
        """Prepare the trial or return its completed results."""

        if self.batch_size < 2 or self.num_workers < 0:
            raise ValueError("Invalid batch size or number of workers.")

        if type(self.save_interval) is not int or self.save_interval < 1:
            raise ValueError("save_interval must be a positive integer.")

        epochs = self.trainer_params.get("epochs", 100)

        if type(epochs) is not int or epochs < 1:
            raise ValueError("epochs must be a positive integer.")

        save_dir = Path(self.save_dir).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)

        config = self.get_config()
        config_path = save_dir / "config.json"
        results_path = save_dir / "results.json"

        expected = [
            save_dir / f"checkpoint_epoch_{epoch}.pt"
            for epoch in range(
                self.save_interval,
                epochs + 1,
                self.save_interval,
            )
        ]

        expected.extend(
            [
                save_dir / "checkpoint_last.pt",
                save_dir / "losses.pdf",
            ]
        )

        generated = [
            results_path,
            save_dir / "results.tmp",
            save_dir / "config.tmp",
            save_dir / "losses.pdf",
            *save_dir.glob("checkpoint*.pt"),
            *save_dir.glob("checkpoint*.pt.tmp"),
        ]

        if not override:
            if config_path.exists():
                existing = json.loads(config_path.read_text(encoding="utf-8"))

                if existing != config:
                    raise ValueError(
                        f"Configuration mismatch in {save_dir}. "
                        "Use --override or another save directory."
                    )

                if results_path.is_file() and all(
                    path.is_file() and path.stat().st_size > 0 for path in expected
                ):
                    try:
                        results = json.loads(results_path.read_text(encoding="utf-8"))

                        if (
                            results.get("epochs_trained") == epochs
                            and len(results.get("history", [])) == epochs
                        ):
                            return results

                    except (ValueError, TypeError, AttributeError):
                        pass

            elif any(path.exists() for path in generated):
                raise ValueError(
                    f"Existing artifacts without configuration in {save_dir}. "
                    "Use --override or another save directory."
                )

        # Remove stale generated artifacts before restarting.
        for path in generated:
            path.unlink(missing_ok=True)

        _save_json(config_path, config)

        return None

    def run(self) -> dict:
        cached = self.prepare()

        if cached is not None:
            return cached

        seed_everything(self.seed)

        save_dir = Path(self.save_dir).resolve()
        results_path = save_dir / "results.json"

        h5_path = get_h5_path(
            seed=self.data_seed,
            data_dir=self.data_dir,
        )

        preprocessor = EventPreprocessor().load(h5_path)

        dataset = SequencePretrainingDataset(
            h5_path,
            preprocessor,
            **self.data_params,
        )

        try:
            if len(dataset) < self.batch_size:
                raise ValueError("Dataset contains fewer entities than batch_size.")

            model_params = {
                **self.model_params,
                "output_dim": None,
            }

            encoder = build_sequence_model(
                model_cls=self.model_cls,
                preprocessor=preprocessor,
                model_params=model_params,
            )

            objective = self.objective_cls(
                preprocessor=preprocessor,
                **self.objective_params,
            )

            projector_params = {
                **self.projector_params,
                "input_dim": encoder.embedding_dim,
                "output_dim": getattr(
                    objective,
                    "output_dim",
                    self.projector_params.get("output_dim", 64),
                ),
            }

            projector = ProjectionHead(**projector_params)

            trainer_params = {
                **self.trainer_params,
                "verbose": False,
            }

            trainer = SequencePretrainer(
                SequencePretrainerConfig(
                    encoder=encoder,
                    projector=projector,
                    objective=objective,
                    **trainer_params,
                )
            )

            loader = dataset.get_dataloader(
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                seed=self.seed,
                training=True,
                drop_last=True,
                pin_memory=trainer.device.type == "cuda",
                persistent_workers=self.num_workers > 0,
            )

            metadata = {
                **self.get_config(),
                "projector_params": projector_params,
                "n_train_samples": len(dataset),
                "preprocessing": {
                    "categorical_fields": preprocessor.categorical_fields,
                    "continuous_fields": preprocessor.continuous_fields,
                    "time_scale": preprocessor.time_scale,
                    "value_mean": float(preprocessor.value_mean),
                    "value_std": float(preprocessor.value_std),
                    "value_floor": float(preprocessor.value_floor),
                    "vocabularies": {
                        k: v.tolist() for k, v in preprocessor.vocabularies.items()
                    },
                },
            }

            checkpoints = []

            def save_checkpoint(epoch, last=False):
                name = "last" if last else f"epoch_{epoch}"
                path = save_dir / f"checkpoint_{name}.pt"

                trainer.save(
                    path,
                    metadata={
                        **metadata,
                        "epoch": epoch,
                        "epochs_trained": epoch,
                    },
                )

                checkpoints.append(
                    {
                        "epoch": epoch,
                        "path": str(path),
                        "last": last,
                    }
                )

                return path

            def on_epoch_end(epoch):
                if epoch % self.save_interval == 0:
                    save_checkpoint(epoch)

            result = trainer.fit(
                loader,
                on_epoch_end=on_epoch_end,
            )

            checkpoint_path = save_checkpoint(
                result["epochs_trained"],
                last=True,
            )

            losses_path = save_dir / "losses.pdf"

            save_loss_plots(
                result["history"],
                losses_path,
                title=(f"{self.model_cls.__name__} - {self.objective_cls.__name__}"),
            )

            results = {
                **metadata,
                "checkpoint_path": str(checkpoint_path),
                "checkpoints": checkpoints,
                "losses_path": str(losses_path),
                **result,
            }

            # Written last: indicates successful completion.
            _save_json(results_path, results)

            return results

        finally:
            dataset.close()
