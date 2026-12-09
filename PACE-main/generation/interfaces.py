"""Minimal interfaces shared by the tokenizer, the model and the engine."""

from __future__ import annotations

from logging import getLogger
from typing import Any, Callable, Dict, Optional

import torch
from torch import nn

from generation.data.sequence_dataset import SequenceDataset


class SequenceTokenizer:
    """
    Turns split datasets into model inputs.

    Subclasses set ``eos_token``, fill ``collate_fn`` per split, and implement
    ``tokenize``, ``vocab_size`` and ``max_token_seq_len``.
    """

    padding_token: int = 0

    def __init__(self, config: Dict[str, Any], dataset: SequenceDataset) -> None:
        self.config = config
        self.logger = getLogger()
        self.eos_token: Optional[int] = None
        self.collate_fn: Dict[str, Optional[Callable]] = {"train": None, "val": None, "test": None}

    def tokenize(self, datasets):
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    @property
    def max_token_seq_len(self) -> int:
        raise NotImplementedError

    def log(self, message: Any, level: str = "info") -> None:
        from generation.engine.logging_utils import log_main
        log_main(message, self.config["accelerator"], self.logger, level=level)


class GenerativeRecommender(nn.Module):
    """A model that is trained with ``forward(batch).loss`` and decodes with ``generate``."""

    def __init__(
        self,
        config: Dict[str, Any],
        dataset: SequenceDataset,
        tokenizer: SequenceTokenizer,
    ) -> None:
        super().__init__()
        self.config = config
        self.dataset = dataset
        self.tokenizer = tokenizer

    @property
    def n_parameters(self) -> str:
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return f"#Total trainable parameters: {n_trainable}"

    def generate(self, batch: Dict[str, torch.Tensor], n_return_sequences: int = 1) -> torch.Tensor:
        """Return predicted code sequences of shape (batch, n_return_sequences, n_digits)."""
        raise NotImplementedError
