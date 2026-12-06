# -*- coding: utf-8 -*-
"""Dataset-level global holdout and VAE split protocol."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from config import PipelineConfig
from datasets.loader import DatasetBundle

PROTOCOL_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class GlobalSplit:
    train_indices: np.ndarray
    test_indices: np.ndarray
    split_hash: str
    cache_path: str


@dataclass(frozen=True)
class VAESplit:
    train_indices: np.ndarray
    val_indices: np.ndarray
    global_split_hash: str
    cache_path: str


def labeled_positions_and_labels(
    dataset: DatasetBundle,
) -> Tuple[np.ndarray, np.ndarray]:
    valid_mask = ~np.isin(
        dataset.labels,
        np.asarray(dataset.ignored_labels, dtype=np.int64),
    )
    positions = np.argwhere(valid_mask).astype(np.int32)
    raw_labels = dataset.labels[positions[:, 0], positions[:, 1]]
    labels = dataset.encode_raw_labels(raw_labels)
    return positions, labels


def indices_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array, dtype=np.int64)
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def stratified_holdout(
    labels: np.ndarray,
    source_indices: np.ndarray,
    holdout_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    retained, holdout = [], []
    for label in np.unique(labels[source_indices]):
        class_indices = source_indices[labels[source_indices] == label]
        class_indices = rng.permutation(class_indices)
        holdout_count = max(1, round(len(class_indices) * holdout_ratio))
        holdout.append(class_indices[:holdout_count])
        retained.append(class_indices[holdout_count:])
    return (
        np.concatenate(retained).astype(np.int64),
        np.concatenate(holdout).astype(np.int64),
    )


def _global_cache_valid(
    cached: np.lib.npyio.NpzFile,
    dataset: DatasetBundle,
    config: PipelineConfig,
    sample_count: int,
) -> bool:
    return bool(
        int(cached["protocol_schema_version"]) == PROTOCOL_SCHEMA_VERSION
        and str(cached["dataset_name"].item()) == dataset.name
        and int(cached["num_samples"]) == sample_count
        and int(cached["gt_mtime_ns"]) == os.stat(dataset.gt_path).st_mtime_ns
        and int(cached["seed"]) == config.seed
        and np.isclose(float(cached["global_test_ratio"]), config.global_test_ratio)
    )


def get_or_create_global_split(
    dataset: DatasetBundle,
    config: PipelineConfig,
) -> GlobalSplit:
    positions, labels = labeled_positions_and_labels(dataset)
    path = config.global_split_cache_path
    if os.path.exists(path):
        try:
            cached = np.load(path, allow_pickle=False)
            if _global_cache_valid(cached, dataset, config, len(labels)):
                train_indices = cached["global_train_indices"].astype(np.int64)
                test_indices = cached["global_test_indices"].astype(np.int64)
                split_hash = indices_hash(train_indices, test_indices)
                if split_hash == str(cached["split_hash"].item()):
                    print(f"[global split] Reusing: {path}")
                    return GlobalSplit(train_indices, test_indices, split_hash, path)
        except (KeyError, OSError, ValueError):
            pass

    all_indices = np.arange(len(labels), dtype=np.int64)
    train_indices, test_indices = stratified_holdout(
        labels,
        all_indices,
        config.global_test_ratio,
        config.seed,
    )
    split_hash = indices_hash(train_indices, test_indices)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        global_train_indices=train_indices,
        global_test_indices=test_indices,
        split_hash=np.asarray(split_hash),
        dataset_name=np.asarray(dataset.name),
        seed=np.asarray(config.seed, dtype=np.int64),
        global_test_ratio=np.asarray(config.global_test_ratio, dtype=np.float64),
        num_samples=np.asarray(len(labels), dtype=np.int64),
        gt_mtime_ns=np.asarray(os.stat(dataset.gt_path).st_mtime_ns, dtype=np.int64),
        protocol_schema_version=np.asarray(
            PROTOCOL_SCHEMA_VERSION,
            dtype=np.int64,
        ),
    )
    print(f"[global split] Created: {path}")
    print(
        f"[global split] train={len(train_indices)} | test={len(test_indices)} | "
        f"hash={split_hash[:12]}"
    )
    return GlobalSplit(train_indices, test_indices, split_hash, path)


def get_or_create_vae_split(
    dataset: DatasetBundle,
    config: PipelineConfig,
    global_split: GlobalSplit,
) -> VAESplit:
    _, labels = labeled_positions_and_labels(dataset)
    path = config.vae_split_cache_path
    if os.path.exists(path):
        try:
            cached = np.load(path, allow_pickle=False)
            valid = bool(
                int(cached["protocol_schema_version"]) == PROTOCOL_SCHEMA_VERSION
                and str(cached["dataset_name"].item()) == dataset.name
                and str(cached["global_split_hash"].item())
                == global_split.split_hash
                and int(cached["seed"]) == config.seed
                and np.isclose(float(cached["vae_val_ratio"]), config.vae_val_ratio)
            )
            if valid:
                print(f"[vae split] Reusing: {path}")
                return VAESplit(
                    cached["vae_train_indices"].astype(np.int64),
                    cached["vae_val_indices"].astype(np.int64),
                    global_split.split_hash,
                    path,
                )
        except (KeyError, OSError, ValueError):
            pass

    train_indices, val_indices = stratified_holdout(
        labels,
        global_split.train_indices,
        config.vae_val_ratio,
        config.seed + 1,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        vae_train_indices=train_indices,
        vae_val_indices=val_indices,
        global_split_hash=np.asarray(global_split.split_hash),
        dataset_name=np.asarray(dataset.name),
        seed=np.asarray(config.seed, dtype=np.int64),
        vae_val_ratio=np.asarray(config.vae_val_ratio, dtype=np.float64),
        protocol_schema_version=np.asarray(
            PROTOCOL_SCHEMA_VERSION,
            dtype=np.int64,
        ),
    )
    print(f"[vae split] Created: {path}")
    print(f"[vae split] train={len(train_indices)} | val={len(val_indices)}")
    return VAESplit(
        train_indices,
        val_indices,
        global_split.split_hash,
        path,
    )


def training_statistics(
    dataset: DatasetBundle,
    global_split: GlobalSplit,
) -> Dict[str, np.ndarray]:
    positions, _ = labeled_positions_and_labels(dataset)
    selected = positions[global_split.train_indices]
    spectra = dataset.cube[selected[:, 0], selected[:, 1], :]
    return {
        "mean": spectra.mean(axis=0).astype(np.float32),
        "std": (spectra.std(axis=0) + 1e-6).astype(np.float32),
    }
