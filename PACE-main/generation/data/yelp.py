"""Yelp loader for a local interaction table plus an item-metadata JSON file."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from generation.data.sequence_dataset import SequenceDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_HEADER = ["uid", "iid", "time"]
YELP_TEXT_FIELDS = ("title", "description", "category")

DEFAULT_INTERACTION_FILES = (
    "data/yelp/yelp.csv",
    "data/yelp/yelp.tsv",
    "data/external/yelp/yelp.csv",
)
DEFAULT_METADATA_FILES = (
    "data/yelp/Yelp.item.json",
    "data/external/yelp/Yelp.item.json",
)


def resolve_input_file(configured: Optional[str], fallbacks: Sequence[str], what: str, hint: str) -> str:
    """Return the first existing path among the configured one and the fallbacks."""
    candidates: List[Path] = []
    if configured:
        configured_path = Path(configured)
        candidates.append(configured_path if configured_path.is_absolute() else REPO_ROOT / configured_path)
    candidates.extend(REPO_ROOT / rel for rel in fallbacks)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"{what} not found. {hint}")


def split_row(line: str) -> List[str]:
    """Split a tab-separated row (or comma-separated when no tab is present)."""
    text = line.strip()
    if not text:
        return []
    separator = "\t" if "\t" in text else ","
    return [field.strip() for field in text.split(separator)]


def read_interaction_table(path: str) -> List[Tuple[str, str, int]]:
    """Read (user, item, timestamp) rows from a ``uid / iid / time`` table."""
    with open(path, "r", encoding="utf-8") as f:
        header = split_row(f.readline())
        if header[:3] != EXPECTED_HEADER:
            raise ValueError(f"Unexpected Yelp header {header}; expected {EXPECTED_HEADER}.")
        rows: List[Tuple[str, str, int]] = []
        for line in f:
            fields = split_row(line)
            if len(fields) >= 3:
                rows.append((fields[0], fields[1], int(float(fields[2]))))
    return rows


def compose_business_sentence(record: Dict[str, Any]) -> str:
    """Join the non-empty text fields of a business with '. '."""
    parts = [
        record[name].strip()
        for name in YELP_TEXT_FIELDS
        if isinstance(record.get(name), str) and record[name].strip()
    ]
    if not parts:
        raise ValueError("Encountered a Yelp item without any text field.")
    return ". ".join(parts) + "."


class YelpDataset(SequenceDataset):
    """
    Yelp interactions in a RecBole-style ``uid / iid / time`` table.

    Item text comes from a JSON file keyed by item id. Ids in that file may be
    zero-based while the interaction table is one-based, so a numeric id ``n``
    falls back to key ``n - 1`` when ``n`` itself is missing.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.log("[DATA] Yelp interactions")
        self.cache_dir = os.path.join(config["cache_dir"], "Yelp")
        self._prepare()

    def _build_item_sentences(self, meta_path: str) -> Dict[str, str]:
        with open(meta_path, "r", encoding="utf-8") as f:
            raw_meta: Dict[str, Any] = json.load(f)

        sentences: Dict[str, str] = {}
        for item in self.item2id:
            if item == "[PAD]":
                continue
            keys = [item, str(int(item) - 1)] if item.isdigit() else [item]
            record = next((raw_meta[k] for k in keys if raw_meta.get(k) is not None), None)
            if record is None:
                raise KeyError(f"No metadata entry for Yelp item {item!r}.")
            sentences[item] = compose_business_sentence(record)
        return sentences

    def _prepare(self) -> None:
        os.makedirs(os.path.join(self.cache_dir, "raw"), exist_ok=True)
        interactions_path = resolve_input_file(
            self.config.get("interactions_path"),
            DEFAULT_INTERACTION_FILES,
            "Yelp interaction table",
            "Pass --interactions_path=/path/to/yelp.csv or put the file under data/yelp/.",
        )
        meta_path = resolve_input_file(
            self.config.get("item_meta_path"),
            DEFAULT_METADATA_FILES,
            "Yelp item metadata",
            "Pass --item_meta_path=/path/to/Yelp.item.json; item text is needed for semantic IDs.",
        )
        self._load_or_build_sequences(lambda: read_interaction_table(interactions_path))
        self._load_or_build_item_text(lambda: self._build_item_sentences(meta_path), mode="sentence")
