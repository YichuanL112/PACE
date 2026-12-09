"""Append one row per run to a CSV summary whose columns may grow over time."""

from __future__ import annotations

import csv
import os
from typing import Any, Dict


def _cell(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return str(list(value))
    if isinstance(value, bool):
        return str(value)
    return value


def append_summary_row(csv_path: str, row: Dict[str, Any]) -> None:
    """
    Append ``row`` (``None`` values dropped) to ``csv_path``.

    New columns are added to the header; existing rows are rewritten with
    empty cells for them.
    """
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    record = {k: _cell(v) for k, v in row.items() if v is not None}

    rows, columns = [], []
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            columns = list(reader.fieldnames or [])
    new_columns = [k for k in record if k not in columns]

    if os.path.exists(csv_path) and not new_columns:
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=columns).writerow(record)
        return

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns + new_columns)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(record)
