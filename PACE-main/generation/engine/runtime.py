"""Process-level setup: random seeds, device detection and file download."""

from __future__ import annotations

import os
import random
from logging import getLogger
from typing import Tuple

import numpy as np
import requests
import torch
from accelerate.utils import set_seed


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) and set cuDNN determinism."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def detect_device() -> Tuple[torch.device, bool]:
    """Return the compute device and whether the run was launched with DDP."""
    use_ddp = bool(os.environ.get("WORLD_SIZE"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, use_ddp


def download_file(url: str, path: str, chunk_size: int = 1 << 20) -> None:
    """Stream ``url`` to ``path``; a partial file is removed if the download fails."""
    logger = getLogger()
    tmp_path = f"{path}.part"
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        logger.error(f"Download failed: {os.path.basename(path)}")
        raise
    logger.info(f"Downloaded {os.path.basename(path)}")
