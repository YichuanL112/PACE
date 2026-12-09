"""Top-k metrics for generated semantic-ID sequences."""

from __future__ import annotations

from typing import Callable, Dict, List

import torch

# Diagnostic metrics defined on code prefixes rather than whole items.
PREFIX_METRICS = ("prefix_c1", "prefix_c2", "shared_prefix_confusion")


class RankingEvaluator:
    """
    Compare beam outputs with the target item.

    ``preds`` has shape (batch, max_k, n_digits) and holds code tokens only.
    ``labels`` has shape (batch, label_len) and holds the target codes followed
    by EOS. A prediction is a hit when it equals the label up to the first EOS.

    Per-sample scores are returned so that the caller can average them over
    the whole split.

    * ``recall`` / ``ndcg``: exact item match (single relevant item).
    * ``prefix_c1`` / ``prefix_c2``: some top-k beam shares the first 1 / 2
      code digits with the target.
    * ``shared_prefix_confusion``: some top-k beam shares the first 2 digits
      but is not the target item.
    """

    def __init__(self, config: Dict, tokenizer) -> None:
        self.topk: List[int] = list(config["topk"])
        self.metrics: List[str] = list(config["metrics"])
        self.maxk = max(self.topk)
        self.eos_token = tokenizer.eos_token
        self._score_fns: Dict[str, Callable[[torch.Tensor, int], torch.Tensor]] = {
            "recall": self._count_hits,
            "ndcg": self._discounted_gain,
            **{name: self._any_hit for name in PREFIX_METRICS},
        }
        unknown = [m for m in self.metrics if m not in self._score_fns]
        if unknown:
            raise ValueError(f"Unknown metrics: {unknown}")

    # ------------------------------------------------------------------
    # Hit matrices, each (batch, max_k) bool
    # ------------------------------------------------------------------
    def _label_lengths(self, labels: torch.Tensor) -> torch.Tensor:
        """Number of label tokens before the first EOS (full width if none)."""
        is_eos = labels == self.eos_token
        width = torch.full((labels.shape[0],), labels.shape[1], dtype=torch.long)
        first_eos = torch.where(is_eos.any(dim=1), is_eos.int().argmax(dim=1), width)
        return first_eos

    def _prefix_matches(self, preds: torch.Tensor, labels: torch.Tensor, length: int) -> torch.Tensor:
        """
        Beams whose first ``length`` tokens equal the target's first ``length``
        tokens. When either side is shorter, both truncated sequences must
        have the same length.
        """
        n_pred = min(length, preds.shape[2])
        n_label = torch.clamp(self._label_lengths(labels), max=length)
        if labels.shape[1] < n_pred:
            return torch.zeros(preds.shape[:2], dtype=torch.bool)
        same_tokens = (preds[:, :, :n_pred] == labels[:, None, :n_pred]).all(dim=2)
        same_length = (n_label == n_pred)[:, None]
        return same_tokens & same_length

    def exact_hits(self, preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Mark only the first (best-ranked) beam that equals the target item."""
        matches = self._prefix_matches(preds, labels, length=max(preds.shape[2], labels.shape[1]))
        return matches & (matches.cumsum(dim=1) == 1)

    # ------------------------------------------------------------------
    # Per-sample scores at cut-off k
    # ------------------------------------------------------------------
    @staticmethod
    def _count_hits(hits: torch.Tensor, k: int) -> torch.Tensor:
        return hits[:, :k].sum(dim=1).float()

    @staticmethod
    def _discounted_gain(hits: torch.Tensor, k: int) -> torch.Tensor:
        ranks = torch.arange(1, hits.shape[1] + 1)
        gains = torch.where(hits, 1.0 / torch.log2(ranks + 1), 0)
        return gains[:, :k].sum(dim=1).float()

    @staticmethod
    def _any_hit(hits: torch.Tensor, k: int) -> torch.Tensor:
        return hits[:, :k].any(dim=1).float()

    def calculate_metrics(self, preds: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return ``{"<metric>@<k>": per-sample scores}`` for the configured metrics."""
        preds = preds.detach().cpu()
        labels = labels.detach().cpu()
        if preds.shape[1] != self.maxk:
            raise ValueError(f"Expected {self.maxk} beams per sample, got {preds.shape[1]}.")

        exact = self.exact_hits(preds, labels)
        hit_tables = {"recall": exact, "ndcg": exact}
        if any(m in PREFIX_METRICS for m in self.metrics):
            c2 = self._prefix_matches(preds, labels, length=2)
            hit_tables.update(
                prefix_c1=self._prefix_matches(preds, labels, length=1),
                prefix_c2=c2,
                shared_prefix_confusion=c2 & ~exact,
            )

        return {
            f"{metric}@{k}": self._score_fns[metric](hit_tables[metric], k)
            for metric in self.metrics
            for k in self.topk
        }
