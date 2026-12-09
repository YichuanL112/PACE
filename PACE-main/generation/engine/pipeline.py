"""End-to-end run: config -> data -> semantic IDs -> model -> train -> test."""

from __future__ import annotations

import os
from logging import getLogger
from typing import Any, Dict, Optional

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from generation.engine import registry
from generation.engine.config import load_config
from generation.engine.logging_utils import basename_only, log_main, setup_logging
from generation.engine.reporting import append_summary_row
from generation.engine.runtime import detect_device, seed_everything

# Config keys recorded in results/experiment_summary.csv for every run.
SUMMARY_KEYS = (
    "run_id", "run_local_time", "dataset", "category", "model", "vq_method", "rand_seed",
    "epochs", "eval_interval", "patience", "train_batch_size", "eval_batch_size",
    "num_beams", "val_metric",
)
SUMMARY_OPTIM_KEYS = ("lr", "weight_decay", "warmup_steps", "dropout_rate")


class Pipeline:
    """
    Build every component of a run in a fixed order (the order matters for
    reproducibility because each step consumes random numbers):

    config -> accelerator -> seeds -> logging -> dataset/split -> tokenizer
    -> model (optionally loading a checkpoint) -> trainer.
    """

    summary_model_keys: tuple = ()

    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        checkpoint_path: Optional[str] = None,
        config_dict: Optional[Dict[str, Any]] = None,
        config_file: Optional[str] = None,
        accelerator: Optional[Accelerator] = None,
    ) -> None:
        components = registry.model_components(model_name)
        self.config = load_config(
            model_name=model_name,
            dataset_name=dataset_name,
            dataset_config=registry.dataset_config_name(dataset_name),
            config_files=config_file,
            overrides=config_dict,
        )
        self.config["device"], self.config["use_ddp"] = detect_device()
        self.checkpoint_path = checkpoint_path

        if accelerator is None:
            if self.config.get("tracker", "tensorboard") != "tensorboard":
                raise ValueError('Only the "tensorboard" tracker is supported.')
            project_dir = os.path.join(
                self.config["tensorboard_log_dir"], str(self.config["dataset"]), str(self.config["model"])
            )
            accelerator = Accelerator(log_with="tensorboard", project_dir=project_dir)
        self.accelerator = accelerator
        self.config["accelerator"] = accelerator

        seed_everything(self.config["rand_seed"], self.config["reproducibility"])
        setup_logging(self.config)
        self.logger = getLogger()
        self.log(f"Device: {self.config['device']}")

        self.raw_dataset = registry.dataset_class(dataset_name)(self.config)
        self.log(str(self.raw_dataset))
        self.split_datasets = self.raw_dataset.split()

        self.tokenizer = components["tokenizer"](self.config, self.raw_dataset)
        self.tokenized_datasets = self.tokenizer.tokenize(self.split_datasets)

        with self.accelerator.main_process_first():
            self.model = components["model"](self.config, self.raw_dataset, self.tokenizer)
            if checkpoint_path is not None:
                self._load_checkpoint(checkpoint_path)
        self.log(self.model)
        self.log(self.model.n_parameters)

        self.trainer = components["trainer"](self.config, self.model, self.tokenizer)

    def _load_checkpoint(self, path: str) -> None:
        strict = self.config.get("checkpoint_strict_load", True)
        state = torch.load(path, map_location=self.config["device"])
        result = self.model.load_state_dict(state, strict=strict)
        self.log(f"Loaded checkpoint {basename_only(path)} (strict={strict})")
        if not strict:
            self.log(
                f"Checkpoint missing_keys={list(result.missing_keys)} "
                f"unexpected_keys={list(result.unexpected_keys)}"
            )

    def _loader(self, split: str, batch_size: int, shuffle: bool) -> DataLoader:
        workers = self.config.get("dataloader_num_workers", 4)
        return DataLoader(
            self.tokenized_datasets[split],
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.tokenizer.collate_fn[split],
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
        )

    def run(self, skip_end_training: bool = False) -> Dict[str, Any]:
        """Train (unless ``steps=0``), reload the best checkpoint and evaluate on test."""
        train_loader = self._loader("train", self.config["train_batch_size"], shuffle=True)
        val_loader = self._loader("val", self.config["eval_batch_size"], shuffle=False)
        test_loader = self._loader("test", self.config["eval_batch_size"], shuffle=False)

        best_epoch, best_val_score = self.trainer.fit(train_loader, val_loader)

        self.accelerator.wait_for_everyone()
        self.model = self.accelerator.unwrap_model(self.model)
        if self.checkpoint_path is None:
            self.model.load_state_dict(torch.load(self.trainer.saved_model_ckpt))
            self.log(f"Loaded best checkpoint {basename_only(self.trainer.saved_model_ckpt)}")
        self.model, test_loader = self.accelerator.prepare(self.model, test_loader)

        test_results = self.trainer.evaluate(test_loader)
        if self.accelerator.is_main_process:
            self.accelerator.log({f"Test_Metric/{k}": v for k, v in test_results.items()})
        self.log(f"Test Results: {test_results}")
        if self.accelerator.is_main_process:
            self._write_summary(best_epoch, best_val_score, test_results)

        self.trainer.end(destroy_process_group=not skip_end_training)
        return {"best_epoch": best_epoch, "best_val_score": best_val_score, "test_results": test_results}

    def _write_summary(self, best_epoch, best_val_score, test_results: Dict[str, float]) -> None:
        saved = self.trainer.saved_model_ckpt if self.checkpoint_path is None else self.checkpoint_path
        row: Dict[str, Any] = {key: self.config.get(key) for key in SUMMARY_KEYS}
        row.update(
            best_epoch=best_epoch,
            best_val_score=best_val_score,
            checkpoint_name=basename_only(self.checkpoint_path),
            saved_model_ckpt_name=basename_only(saved),
        )
        for key in SUMMARY_OPTIM_KEYS + tuple(self.summary_model_keys):
            row[key] = self.config.get(key)
        row.update({f"test_{name}": value for name, value in test_results.items()})

        csv_path = os.path.join(self.config["results_dir"], "experiment_summary.csv")
        append_summary_row(csv_path, row)
        self.log(f"Experiment summary appended to {csv_path}")

    def log(self, message: Any, level: str = "info") -> None:
        log_main(message, self.config["accelerator"], self.logger, level=level)
