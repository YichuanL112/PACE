"""Name -> class lookup for datasets and models used by the command line."""

from __future__ import annotations

from typing import Dict, Type


def dataset_class(name: str):
    from generation.data import DATASETS
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; available: {sorted(DATASETS)}")
    return DATASETS[name]


def dataset_config_name(name: str) -> str:
    from generation.data import DATASET_CONFIGS
    if name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset {name!r}; available: {sorted(DATASET_CONFIGS)}")
    return DATASET_CONFIGS[name]


def _pace_components() -> Dict[str, Type]:
    from generation.models.PACE import PACE, PACEPipeline, PACETrainer
    from tokenizer.pace import PACETokenizer
    return {"model": PACE, "tokenizer": PACETokenizer, "trainer": PACETrainer, "pipeline": PACEPipeline}


MODEL_COMPONENTS = {"PACE": _pace_components}


def model_components(name: str) -> Dict[str, Type]:
    """Return the model, tokenizer, trainer and pipeline classes for ``name``."""
    if name not in MODEL_COMPONENTS:
        raise ValueError(f"Unknown model {name!r}; available: {sorted(MODEL_COMPONENTS)}")
    return MODEL_COMPONENTS[name]()
