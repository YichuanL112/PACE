"""Item-text normalization used to build the sentence fed to the text encoder."""

from __future__ import annotations

import html
import re
from typing import Any, Iterable

_TAG_PATTERN = re.compile(r"<[^>]+>")
_CONTROL_WS_PATTERN = re.compile(r"[\n\t]")
_MULTI_SPACE_PATTERN = re.compile(r" +")
_NON_ASCII_PATTERN = re.compile(r"[^\x00-\x7F]")

# Item fields (in order) that make up the item sentence for Amazon metadata.
AMAZON_TEXT_FIELDS: tuple[str, ...] = (
    "title",
    "price",
    "brand",
    "feature",
    "categories",
    "description",
)


def normalize_text(value: Any) -> str:
    """
    Convert a raw metadata value into a single-line ASCII string.

    Lists are joined with ", ". HTML entities are unescaped, markup tags are
    dropped, tabs/newlines become spaces, runs of spaces collapse to one, and
    every non-ASCII character is replaced by a space.
    """
    if isinstance(value, list):
        text = ", ".join(str(v) for v in value)
    else:
        text = value
    text = html.unescape(text).strip()
    text = _TAG_PATTERN.sub("", text)
    text = _CONTROL_WS_PATTERN.sub(" ", text)
    text = _MULTI_SPACE_PATTERN.sub(" ", text)
    text = _NON_ASCII_PATTERN.sub(" ", text)
    return text


def _render_category_paths(paths: Iterable[list]) -> str:
    """
    Render nested category paths as one comma-separated sentence.

    Every category name loses its final character before joining; this keeps
    the item sentences identical to the ones used for the reported results
    (and therefore to the released semantic-ID cache).
    """
    names = [normalize_text(name)[:-1] for path in paths for name in path]
    return ", ".join(names) + "."


def render_field(value: Any) -> str:
    """Render one metadata field as a sentence fragment (with trailing space)."""
    if isinstance(value, float):
        fragment = f"{value}."
    elif isinstance(value, list) and value and isinstance(value[0], list):
        fragment = _render_category_paths(value)
    elif isinstance(value, list):
        fragment = "".join(normalize_text(v) for v in value)
    else:
        fragment = normalize_text(value)
    return fragment + " "


def compose_item_sentence(record: dict, fields: Iterable[str] = AMAZON_TEXT_FIELDS) -> str:
    """Concatenate the rendered fragments of the fields present in ``record``."""
    return "".join(render_field(record[name]) for name in fields if name in record)
