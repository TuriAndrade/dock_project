"""Independent self-supervised sequence pretraining experiments."""

from dataclasses import dataclass
from pathlib import Path

from torch import nn

from ..config import (
    PROJECT_ROOT,
    DATA_DIR,
    DECISION_TIME,
    DEFAULT_SEED,
    DEFAULT_DATA_FRACTION,
    DEFAULT_NUM_WORKERS,
)
from ..data import SequencePretrainingDataset, get_h5_path
from ..models import SequenceModel, ProjectionHead
from ..trainers import (
    SequencePretrainer,
    SequencePretrainerConfig,
    save_loss_plots,
)
from ..utils import save_json, file_signature
from .utils import (
    seed_everything,
    preprocessing_metadata,
    prepare_run,
)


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
    data_fraction: float = DEFAULT_DATA_FRACTION
    subset_seed: int = DEFAULT_SEED

    batch_size: int = 128
    num_workers: int = DEFAULT_NUM_WORKERS

    save_interval: int = 20

    def get_config(self) -> dict:
        return {
            "stage": "pretraining",
            "model": self.model_cls.__name__,
            "objective": self.objective_cls.__name__,
            "model_params": {
                **self.model_params,
                "output_dim": None,
            },
            "projector_params": dict(self.projector_params),
            "objective_params": dict(self.objective_params),
            "trainer_params": {
                "verbose": False,
                "epochs": 100,
                **self.trainer_params,
            },
            "data_params": dict(self.data_params),
            "seed": self.seed,
            "data_seed": self.data_seed,
            "data_dir": str((PROJECT_ROOT / self.data_dir).resolve()),
            "data_fraction": self.data_fraction,
            "subset_seed": self.subset_seed,
            "decision_time": DECISION_TIME,
            "dataset_signature": file_signature(
                get_h5_path(seed=self.data_seed, data_dir=self.data_dir)
            ),
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "save_interval": self.save_interval,
        }

    def run(self, override=False) -> dict:
        if self.batch_size < 2 or self.num_workers < 0:
            raise ValueError("Invalid batch size or number of workers.")

        if type(self.save_interval) is not int or self.save_interval < 1:
            raise ValueError("save_interval must be a positive integer.")

        save_dir = Path(self.save_dir).resolve()
        config = self.get_config()

        epochs = config["trainer_params"]["epochs"]

        if type(epochs) is not int or epochs < 1:
            raise ValueError("epochs must be a positive integer.")

        artifacts = [
            "checkpoint_last.pt",
            "losses.pdf",
            *(
                f"checkpoint_epoch_{epoch}.pt"
                for epoch in range(
                    self.save_interval,
                    epochs + 1,
                    self.save_interval,
                )
            ),
        ]

        cached = prepare_run(save_dir, config, artifacts, override)

        if cached is not None:
            return cached

        seed_everything(self.seed)

        dataset = SequencePretrainingDataset(
            data_dir=self.data_dir,
            data_seed=self.data_seed,
            data_fraction=self.data_fraction,
            subset_seed=self.subset_seed,
            **self.data_params,
        )

        try:
            if len(dataset) < self.batch_size:
                raise ValueError("Dataset contains fewer entities than batch_size.")

            preprocessor = dataset.preprocessor

            encoder = self.model_cls(
                vocabulary_sizes=preprocessor.vocabulary_sizes,
                categorical_fields=preprocessor.categorical_fields,
                n_continuous=len(preprocessor.continuous_fields),
                **config["model_params"],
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

            trainer = SequencePretrainer(
                SequencePretrainerConfig(
                    encoder=encoder,
                    projector=projector,
                    objective=objective,
                    **config["trainer_params"],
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
                **config,
                "projector_params": projector_params,
                "preprocessing": preprocessing_metadata(preprocessor),
                "n_train_samples": len(dataset),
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
                **result,
                "checkpoint_path": str(checkpoint_path),
                "checkpoints": checkpoints,
                "losses_path": str(losses_path),
            }

            save_json(save_dir / "results.json", results)

            return results

        finally:
            dataset.close()
