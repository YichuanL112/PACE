"""Logging setup and helpers that keep local paths out of logs and file names."""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import re
import sys
from logging import getLogger
from typing import Any, Dict, List, Optional

# CLI options whose values are paths; only the base name is logged.
PATH_OPTIONS = {
    "--checkpoint",
    "--config_file",
    "--interactions_path",
    "--item_meta_path",
    "--data_path",
    "--ckpt_dir",
    "--output_root",
}

_POSIX_PATH = re.compile(r"(?<![:/])/[^\s,'\"()]+")
_WINDOWS_PATH = re.compile(r"(?<!\w)[A-Za-z]:\\[^\s,'\"()]+")
_MAX_ARGS_IN_NAME = 80


def timestamp() -> str:
    return datetime.datetime.now().strftime("%b-%d-%Y_%H-%M")


def basename_only(path: Optional[str]) -> Optional[str]:
    """Reduce a path to its last component (``None`` and '' pass through)."""
    if not path:
        return path
    trimmed = str(path).rstrip("/\\")
    return os.path.basename(trimmed) or trimmed


def strip_paths(message: str) -> str:
    """Replace absolute POSIX/Windows paths inside ``message`` by their base names."""
    message = _POSIX_PATH.sub(lambda m: basename_only(m.group(0)), message)
    return _WINDOWS_PATH.sub(lambda m: basename_only(m.group(0)), message)


def safe_argv(argv: Optional[List[str]] = None) -> List[str]:
    """Command-line arguments with path values reduced to base names."""
    cleaned: List[str] = []
    for arg in sys.argv if argv is None else argv:
        text = str(arg)
        if text.startswith("--") and "=" in text:
            key, value = text.split("=", 1)
            if key in PATH_OPTIONS or "/" in value or "\\" in value:
                text = f"{key}={basename_only(value)}"
        elif "/" in text or "\\" in text:
            text = basename_only(text)
        cleaned.append(text)
    return cleaned


def run_name(config: Dict[str, Any], suffix: str = "") -> str:
    """
    File stem shared by the log, checkpoint and tensorboard run:
    ``<run_id>-<cli args>-<start time>-<config hash><suffix>``.
    """
    config_text = "".join(str(v) for k, v in config.items() if k != "accelerator")
    digest = hashlib.md5(config_text.encode("utf-8")).hexdigest()[:6]
    args_text = "_".join(safe_argv())
    if len(args_text) > _MAX_ARGS_IN_NAME:
        args_text = args_text[: _MAX_ARGS_IN_NAME - 3] + "..."
    return f"{config['run_id']}-{args_text}-{config['run_local_time']}-{digest}{suffix}"


def loggable_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of ``config`` with runtime objects removed and paths shortened."""
    out: Dict[str, Any] = {}
    for key, value in config.items():
        if key in ("accelerator", "device"):
            continue
        if isinstance(value, (list, tuple)):
            value = str(list(value))
        elif isinstance(value, str) and (
            key.endswith("_path") or (key.endswith("_dir") and os.path.isabs(value))
        ):
            value = basename_only(value)
        out[key] = value
    return out


def setup_logging(config: Dict[str, Any]) -> str:
    """Log to stdout and to ``<log_dir>/<dataset>/<model>/<run name>.log``."""
    log_dir = os.path.join(config["log_dir"], str(config["dataset"]), str(config["model"]))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, run_name(config, suffix=".log"))

    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)-15s %(levelname)s  %(message)s", "%a %d %b %Y %H:%M:%S")
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    logging.basicConfig(level=logging.INFO, handlers=[stream_handler, file_handler])

    accelerator = config["accelerator"]
    if accelerator.is_main_process:
        logger = getLogger()
        rule = "=" * 80
        logger.info(rule)
        logger.info("Command line: " + " ".join(safe_argv()))
        logger.info(rule)
        logger.info("Configuration:")
        for key, value in sorted(loggable_config(config).items()):
            logger.info(f"  {key}: {value}")
        logger.info(rule)
    else:
        from datasets.utils.logging import disable_progress_bar
        disable_progress_bar()
    return log_path


def log_main(message: Any, accelerator, logger: logging.Logger, level: str = "info") -> None:
    """Log on the main process only, with local paths stripped from strings."""
    if not accelerator.is_main_process:
        return
    if isinstance(message, str):
        message = strip_paths(message)
    if level not in ("info", "warning", "error", "debug"):
        raise ValueError(f"Invalid log level: {level}")
    getattr(logger, level)(message)
