"""Shared state and splitting logic for user-item interaction sequences."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from logging import getLogger
from typing import Any, Dict, Iterable, List, Optional, Tuple

from datasets import Dataset

PAD_TOKEN = "[PAD]"
SPLIT_NAMES = ("train", "val", "test")


def group_by_user_in_time_order(interactions: Iterable[Tuple[str, str, int]]) -> Dict[str, List[str]]:
    """
    Turn (user, item, timestamp) records into chronological item lists.

    Users keep the order of their first appearance. Within a user, items are
    sorted by timestamp with a stable sort, so ties keep the file order.
    """
    timeline: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for user, item, timestamp in interactions:
        timeline[user].append((item, timestamp))
    return {
        user: [item for item, _ in sorted(events, key=lambda event: event[1])]
        for user, events in timeline.items()
    }


class SequenceDataset:
    """
    Base class for sequential-recommendation datasets.

    Subclasses fill ``user_sequences`` (raw user id -> chronological raw item
    ids), ``id_mapping`` and ``item2meta`` by implementing ``_prepare``. This
    class provides the id-mapping helpers, the leave-one-out split, and a
    small JSON cache under ``<cache_dir>/processed``.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.accelerator = config["accelerator"]
        self.logger = getLogger()

        self.user_sequences: Dict[str, List[str]] = {}
        self.id_mapping: Dict[str, Any] = {
            "user2id": {PAD_TOKEN: 0},
            "item2id": {PAD_TOKEN: 0},
            "id2user": [PAD_TOKEN],
            "id2item": [PAD_TOKEN],
        }
        self.item2meta: Optional[Dict[str, Any]] = None
        self.split_data: Optional[Dict[str, Dataset]] = None
        self.cache_dir: str = ""

    # ------------------------------------------------------------------
    # Statistics and id lookup
    # ------------------------------------------------------------------
    @property
    def all_item_seqs(self) -> Dict[str, List[str]]:
        """Alias used by the tokenizer."""
        return self.user_sequences

    @property
    def user2id(self) -> Dict[str, int]:
        return self.id_mapping["user2id"]

    @property
    def item2id(self) -> Dict[str, int]:
        return self.id_mapping["item2id"]

    @property
    def n_users(self) -> int:
        """Number of users, including the padding entry."""
        return len(self.user2id)

    @property
    def n_items(self) -> int:
        """Number of items, including the padding entry."""
        return len(self.item2id)

    @property
    def n_interactions(self) -> int:
        return sum(len(items) for items in self.user_sequences.values())

    @property
    def avg_item_seq_len(self) -> float:
        return self.n_interactions / self.n_users

    def __str__(self) -> str:
        return (
            f"[Dataset] {self.__class__.__name__}: "
            f"users={self.n_users}, items={self.n_items}, "
            f"interactions={self.n_interactions}, "
            f"avg_seq_len={self.avg_item_seq_len:.2f}"
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _register_sequences(self, sequences: Dict[str, List[str]]) -> None:
        """Assign integer ids in first-seen order (0 is reserved for padding)."""
        for user, items in sequences.items():
            if user not in self.user2id:
                self.user2id[user] = len(self.id_mapping["id2user"])
                self.id_mapping["id2user"].append(user)
            for item in items:
                if item not in self.item2id:
                    self.item2id[item] = len(self.id_mapping["id2item"])
                    self.id_mapping["id2item"].append(item)
            self.user_sequences[user] = list(items)

    def _processed_dir(self) -> str:
        path = os.path.join(self.cache_dir, "processed")
        os.makedirs(path, exist_ok=True)
        return path

    def _load_or_build_sequences(self, build_interactions) -> None:
        """
        Load cached sequences/id maps, or build them from ``build_interactions()``.

        ``build_interactions`` returns an iterable of (user, item, timestamp).
        """
        processed = self._processed_dir()
        seq_path = os.path.join(processed, "all_item_seqs.json")
        map_path = os.path.join(processed, "id_mapping.json")
        if os.path.exists(seq_path) and os.path.exists(map_path):
            self.log("[DATA] Loading cached interaction sequences")
            with open(seq_path, "r", encoding="utf-8") as f:
                self.user_sequences = json.load(f)
            with open(map_path, "r", encoding="utf-8") as f:
                self.id_mapping = json.load(f)
            return

        self.log("[DATA] Building interaction sequences")
        self._register_sequences(group_by_user_in_time_order(build_interactions()))
        with open(seq_path, "w", encoding="utf-8") as f:
            json.dump(self.user_sequences, f)
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(self.id_mapping, f)

    def _load_or_build_item_text(self, build_item_text, mode: str = "sentence") -> None:
        """Load cached item sentences, or build them from ``build_item_text()``."""
        if mode == "none":
            self.item2meta = None
            return
        if mode != "sentence":
            raise ValueError(f"Unsupported metadata mode: {mode!r} (expected 'sentence' or 'none').")

        meta_path = os.path.join(self._processed_dir(), "metadata.sentence.json")
        if os.path.exists(meta_path):
            self.log("[DATA] Loading cached item sentences")
            with open(meta_path, "r", encoding="utf-8") as f:
                self.item2meta = json.load(f)
            return

        self.log("[DATA] Building item sentences")
        self.item2meta = build_item_text()
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.item2meta, f)

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------
    def _leave_one_out(self) -> Dict[str, Dataset]:
        """
        Leave-one-out split: the last item is the test target, the second to
        last the validation target, and the rest is used for training.

        Each split stores the full prefix it may use (the target is the last
        element of ``item_seq``).
        """
        columns: Dict[str, Dict[str, list]] = {
            name: {"user": [], "item_seq": []} for name in SPLIT_NAMES
        }
        # (split, number of trailing items removed, minimum sequence length)
        plan = (("test", 0, 1), ("val", 1, 2), ("train", 2, 3))
        for user, items in self.user_sequences.items():
            for name, n_drop, min_len in plan:
                if len(items) >= min_len:
                    columns[name]["user"].append(user)
                    columns[name]["item_seq"].append(items[: len(items) - n_drop])
        return {name: Dataset.from_dict(columns[name]) for name in SPLIT_NAMES}

    def split(self) -> Dict[str, Dataset]:
        if self.split_data is None:
            strategy = self.config["split"]
            if strategy not in ("leave_one_out", "last_out"):
                raise ValueError(f"Unsupported split strategy: {strategy!r}")
            self.split_data = self._leave_one_out()
        return self.split_data

    def log(self, message: Any, level: str = "info") -> None:
        from generation.engine.logging_utils import log_main
        log_main(message, self.accelerator, self.logger, level=level)
