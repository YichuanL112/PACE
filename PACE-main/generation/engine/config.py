"""Configuration loading: YAML layers plus ``--key=value`` overrides."""

from __future__ import annotations

import ast
import os
from logging import getLogger
from typing import Any, Dict, Iterable, List, Optional, Union

import yaml

from generation.engine.logging_utils import timestamp

CONFIG_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "configs")
_PLAIN_TYPES = (str, int, float, bool, list, dict, tuple)


def parse_value(text: str) -> Any:
    """
    Interpret a string as a Python literal when possible.

    ``"3e-3"`` -> 0.003, ``"[5,10]"`` -> [5, 10], ``"None"`` -> None,
    ``"true"`` -> True; anything else (e.g. ``"Beauty"``) stays a string.
    """
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        lowered = text.lower()
        return lowered == "true" if lowered in ("true", "false") else text
    if value is not None and not isinstance(value, _PLAIN_TYPES):
        return text
    return value


def parse_cli_overrides(args: Iterable[str]) -> Dict[str, Any]:
    """Turn ``["--lr=3e-3", "--category=Beauty"]`` into ``{"lr": 0.003, "category": "Beauty"}``."""
    overrides: Dict[str, Any] = {}
    for arg in args:
        if "=" not in arg or not arg.startswith("--"):
            raise ValueError(f"Expected --key=value, got {arg!r}.")
        key, value = arg[2:].split("=", 1)
        overrides[key] = parse_value(value)
    return overrides


def _read_yaml(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        getLogger().warning(f"Config file not found: {os.path.basename(path)}")
        return {}


def load_config(
    model_name: str,
    dataset_name: str,
    dataset_config: str,
    config_files: Optional[Union[str, List[str]]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Merge configuration layers; later layers win:
    ``default.yaml`` < ``datasets/<dataset_config>.yaml`` < ``<model>.yaml``
    < extra ``config_files`` < ``overrides``.
    """
    config: Dict[str, Any] = {"dataset": dataset_name, "model": model_name}
    layers = [
        os.path.join(CONFIG_ROOT, "default.yaml"),
        os.path.join(CONFIG_ROOT, "datasets", f"{dataset_config}.yaml"),
        os.path.join(CONFIG_ROOT, f"{model_name}.yaml"),
    ]
    if config_files:
        layers.extend([config_files] if isinstance(config_files, str) else config_files)
    for path in layers:
        config.update(_read_yaml(path))
    if overrides:
        config.update(overrides)
    config["run_local_time"] = timestamp()
    return {k: parse_value(v) if isinstance(v, str) else v for k, v in config.items()}
