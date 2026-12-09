"""Amazon Product Reviews (2014 release, 5-core) loader."""

from __future__ import annotations

import ast
import gzip
import json
import os
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
from tqdm import tqdm

from generation.data.sequence_dataset import SequenceDataset
from generation.data.text import AMAZON_TEXT_FIELDS, compose_item_sentence
from generation.engine.runtime import download_file

SNAP_BASE_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles"
SUPPORTED_CATEGORIES = ("Beauty", "Sports_and_Outdoors", "Toys_and_Games")

# Seed applied right before preprocessing; later random draws depend on it.
PREPROCESS_SEED = 2025


def raw_file_names(category: str) -> Dict[str, str]:
    """File names of the 5-core review file and the metadata file on SNAP."""
    return {
        "reviews": f"reviews_{category}_5.json.gz",
        "meta": f"meta_{category}.json.gz",
    }


def iter_python_literal_lines(path: str) -> Iterator[Dict[str, Any]]:
    """
    Yield one record per line of a gzipped file written as Python literals.

    The 2014 metadata files use single-quoted dict literals rather than JSON.
    Lowercase ``true``/``false`` are capitalised everywhere on the line before
    parsing (also inside text values); the released item sentences were built
    this way, so it is kept for consistency.
    """
    with gzip.open(path, "rb") as f:
        for raw_line in f:
            line = raw_line.replace(b"true", b"True").replace(b"false", b"False")
            yield ast.literal_eval(line.decode("utf-8"))


def read_review_events(path: str) -> List[Tuple[str, str, int]]:
    """Read (user, item, unix timestamp) triples from a 5-core review file."""
    events: List[Tuple[str, str, int]] = []
    for record in iter_python_literal_lines(path):
        events.append((record["reviewerID"], record["asin"], int(record["unixReviewTime"])))
    return events


class AmazonReviewsDataset(SequenceDataset):
    """
    One Amazon category. Raw files are downloaded on first use into
    ``<cache_dir>/AmazonReviews2014/<category>/raw``; processed sequences and
    item sentences are cached next to them in ``processed``.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.category = config["category"]
        if self.category not in SUPPORTED_CATEGORIES:
            raise ValueError(
                f"Unsupported Amazon category {self.category!r}; "
                f"choose one of {list(SUPPORTED_CATEGORIES)}."
            )
        self.log(f"[DATA] Amazon Reviews 2014, category={self.category}")
        self.cache_dir = os.path.join(config["cache_dir"], "AmazonReviews2014", self.category)
        self._prepare()

    def _fetch_raw_files(self) -> Dict[str, str]:
        raw_dir = os.path.join(self.cache_dir, "raw")
        os.makedirs(raw_dir, exist_ok=True)
        paths: Dict[str, str] = {}
        with self.accelerator.main_process_first():
            for kind, name in raw_file_names(self.category).items():
                local_path = os.path.join(raw_dir, name)
                if not os.path.exists(local_path):
                    download_file(f"{SNAP_BASE_URL}/{name}", local_path)
                paths[kind] = local_path
        return paths

    def _build_item_sentences(self, meta_path: str) -> Dict[str, str]:
        """Item sentence for every item that appears in the interaction data."""
        known_items = set(self.item2id)
        records: Dict[str, Dict[str, Any]] = {}
        for record in tqdm(iter_python_literal_lines(meta_path), desc="metadata"):
            if record["asin"] in known_items:
                records[record["asin"]] = record
        return {
            asin: compose_item_sentence(record, AMAZON_TEXT_FIELDS)
            for asin, record in records.items()
        }

    def _prepare(self) -> None:
        raw_paths = self._fetch_raw_files()
        np.random.seed(PREPROCESS_SEED)
        self._load_or_build_sequences(lambda: read_review_events(raw_paths["reviews"]))
        self._load_or_build_item_text(
            lambda: self._build_item_sentences(raw_paths["meta"]),
            mode=self.config.get("metadata", "sentence"),
        )


class AmazonBeautyDataset(AmazonReviewsDataset):
    """Shortcut for ``AmazonReviewsDataset`` with ``category=Beauty``."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__({**config, "category": "Beauty"})
