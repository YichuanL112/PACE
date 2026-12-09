"""Training loop with validation-based model selection and early stopping."""

from __future__ import annotations

import math
import os
from collections import OrderedDict, defaultdict
from logging import getLogger
from typing import Any, Dict, Optional, Tuple

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler

from generation.engine.logging_utils import log_main, loggable_config, run_name
from generation.metrics import RankingEvaluator


class Trainer:
    """
    AdamW + cosine schedule with warm-up. Every ``eval_interval`` epochs the
    model is decoded on the validation split; the best ``val_metric`` score is
    checkpointed, and training stops after ``patience`` epochs without
    improvement.
    """

    def __init__(self, config: Dict[str, Any], model: torch.nn.Module, tokenizer) -> None:
        self.config = config
        self.model = model
        self.accelerator = config["accelerator"]
        self.evaluator = RankingEvaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = os.path.join(config["ckpt_dir"], run_name(config, suffix=".pth"))
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _planned_steps(self, train_loader) -> int:
        steps = self.config.get("steps")
        return int(steps) if steps is not None else len(train_loader) * self.config["epochs"]

    def _start_tracking(self) -> None:
        if self.config.get("tracker", "tensorboard") != "tensorboard":
            raise ValueError('Only the "tensorboard" tracker is supported.')
        self.accelerator.init_trackers(
            project_name=run_name(self.config),
            config=loggable_config(self.config),
            init_kwargs={"tensorboard": {"flush_secs": 60}},
        )

    def _save_checkpoint(self, epoch: int) -> None:
        if not self.accelerator.is_main_process:
            return
        model = self.accelerator.unwrap_model(self.model) if self.config["use_ddp"] else self.model
        torch.save(model.state_dict(), self.saved_model_ckpt)
        self.log(f"[Epoch {epoch}] Saved checkpoint {self.saved_model_ckpt}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int, loader, optimizer, scheduler) -> float:
        self.model.train()
        max_norm = self.config["max_grad_norm"]
        loss_sum = 0.0
        for batch in tqdm(loader, total=len(loader), desc=f"Train [epoch {epoch}]"):
            optimizer.zero_grad()
            loss = self.model(batch).loss
            self.accelerator.backward(loss)
            if max_norm is not None:
                clip_grad_norm_(self.model.parameters(), max_norm)
            optimizer.step()
            scheduler.step()
            loss_sum = loss_sum + loss.item()
        return loss_sum / len(loader)

    def fit(self, train_loader, val_loader) -> Tuple[Optional[int], Optional[float]]:
        """Train and return (best epoch, best validation score)."""
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["lr"],
            weight_decay=self.config["weight_decay"],
        )
        total_steps = self._planned_steps(train_loader)
        if total_steps == 0:
            self.log("steps=0: skipping training.")
            return None, None
        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=self.config["warmup_steps"],
            num_training_steps=total_steps,
        )
        self.model, optimizer, train_loader, val_loader, scheduler = self.accelerator.prepare(
            self.model, optimizer, train_loader, val_loader, scheduler
        )
        self._start_tracking()

        steps_per_epoch = len(train_loader) * self.accelerator.num_processes
        n_epochs = math.ceil(total_steps / steps_per_epoch)
        patience = self.config["patience"]
        best_epoch, best_score = 0, -1

        for epoch in range(1, n_epochs + 1):
            train_loss = self._train_epoch(epoch, train_loader, optimizer, scheduler)
            self.accelerator.log({"Loss/train_loss": train_loss}, step=epoch)
            self.log(f"[Epoch {epoch}] Train Loss: {train_loss}")

            if epoch % self.config["eval_interval"] != 0:
                continue
            val_results = self.evaluate(val_loader, split="val")
            if self.accelerator.is_main_process:
                self.accelerator.log({f"Val_Metric/{k}": v for k, v in val_results.items()}, step=epoch)
                self.log(f"[Epoch {epoch}] Val Results: {val_results}")
            score = val_results[self.config["val_metric"]]
            if score > best_score:
                best_epoch, best_score = epoch, score
                self._save_checkpoint(epoch)
            if patience is not None and epoch - best_epoch >= patience:
                self.log(f"Early stopping at epoch {epoch}")
                break

        self.log(f"Best epoch: {best_epoch}, Best val score: {best_score}")
        return best_epoch, best_score

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, loader, split: str = "test") -> "OrderedDict[str, float]":
        """Decode ``loader`` and return metrics averaged over all samples."""
        self.model.eval()
        model = self.accelerator.unwrap_model(self.model)
        per_sample = defaultdict(list)
        for batch in tqdm(loader, total=len(loader), desc=f"Eval [{split}]"):
            batch = {k: v.to(self.accelerator.device) for k, v in batch.items()}
            preds = model.generate(batch, n_return_sequences=self.evaluator.maxk)
            labels = batch["labels"]
            if self.config["use_ddp"]:
                preds, labels = self.accelerator.gather_for_metrics((preds, labels))
            for key, scores in self.evaluator.calculate_metrics(preds, labels).items():
                per_sample[key].append(scores)

        results: "OrderedDict[str, float]" = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                key = f"{metric}@{k}"
                results[key] = torch.cat(per_sample[key]).mean().item()
        return results

    def end(self, destroy_process_group: bool = True) -> None:
        """Close trackers; optionally keep the process group for further runs."""
        if destroy_process_group:
            self.accelerator.end_training()
            return
        for tracker in self.accelerator.trackers:
            tracker.finish()
        self.accelerator.trackers = []

    def log(self, message: Any, level: str = "info") -> None:
        log_main(message, self.accelerator, self.logger, level=level)
