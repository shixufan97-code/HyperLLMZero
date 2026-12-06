# -*- coding: utf-8 -*-
"""Dataset registry for the shared spectral-spatial experiment framework."""

from __future__ import annotations

import os
from typing import Callable, Dict, Tuple

from config import CONFIG_DIR, DatasetConfig, load_dataset_config
from datasets.loader import DatasetBundle, load_dataset_bundle, load_muufl_bundle


DatasetLoader = Callable[[DatasetConfig], DatasetBundle]
_LONGKOU_CONFIG = os.path.join(CONFIG_DIR, "datasets", "LongKou.json")
_REGISTRY: Dict[str, Tuple[str, DatasetLoader]] = {
    "longkou": (_LONGKOU_CONFIG, load_dataset_bundle),
}


def get_dataset_config(name: str) -> DatasetConfig:
    key = name.strip().lower()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown dataset {name!r}. Available: {available}")
    config_path, _ = _REGISTRY[key]
    return load_dataset_config(config_path)


def get_dataset(name: str) -> DatasetBundle:
    key = name.strip().lower()
    dataset_config = get_dataset_config(name)
    _, loader = _REGISTRY[key]
    return loader(dataset_config)


def get_label_ids(name: str) -> Tuple[int, ...]:
    return get_dataset_config(name).label_ids
