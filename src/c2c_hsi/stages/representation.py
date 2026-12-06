# -*- coding: utf-8 -*-
"""Pluggable representations for full-method and VAE-geometry ablations."""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
from sklearn.decomposition import IncrementalPCA, PCA

from config import CACHE_SCHEMA_VERSION, PipelineConfig
from datasets.loader import DatasetBundle
from datasets.protocol import GlobalSplit, labeled_positions_and_labels, training_statistics
from stages.latent import get_latents, load_vae


def _pca_cache_path(config: PipelineConfig, dataset: DatasetBundle) -> str:
    base_dir = os.path.join(
        os.path.dirname(config.latent_cache_path),
        "ablations",
    )
    requested_dim = (
        config.pca_component_count
        if config.pca_component_count is not None
        else dataset.encoder.latent_dim
    )
    if config.pca_input_mode == "patch":
        filename = (
            f"{dataset.name}_patch_pca_dim{requested_dim}"
            f"_patch{dataset.encoder.patch_size}_seed{config.seed}.npz"
        )
    else:
        # Preserve the established filename so all existing spectral-PCA caches
        # remain reusable byte-for-byte.
        filename = (
            f"{dataset.name}_spectral_pca_dim{requested_dim}_seed{config.seed}.npz"
        )
    return os.path.join(base_dir, filename)


def _pca_input_dimension(config: PipelineConfig, dataset: DatasetBundle) -> int:
    if config.pca_input_mode == "patch":
        return (
            dataset.physical_bands
            * dataset.encoder.patch_size
            * dataset.encoder.patch_size
        )
    return dataset.physical_bands


def _pca_cache_is_current(
    path: str,
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: GlobalSplit,
) -> bool:
    if not os.path.exists(path):
        return False
    try:
        cached = np.load(path, allow_pickle=False)
        expected_dim = min(
            config.pca_component_count or dataset.encoder.latent_dim,
            _pca_input_dimension(config, dataset),
            len(global_split.train_indices) - 1,
        )
        cached_mode = (
            str(cached["pca_input_mode"].item())
            if "pca_input_mode" in cached.files
            else "spectrum"
        )
        cached_patch_size = (
            int(cached["pca_patch_size"])
            if "pca_patch_size" in cached.files
            else 0
        )
        expected_patch_size = (
            dataset.encoder.patch_size if config.pca_input_mode == "patch" else 0
        )
        return bool(
            int(cached["cache_schema_version"]) == CACHE_SCHEMA_VERSION
            and str(cached["dataset_name"].item()) == dataset.name
            and str(cached["global_split_hash"].item()) == global_split.split_hash
            and int(cached["seed"]) == config.seed
            and int(cached["latent_dim"]) == expected_dim
            and cached_mode == config.pca_input_mode
            and cached_patch_size == expected_patch_size
            and int(cached["data_mtime_ns"])
            == os.stat(dataset.raw_data_path).st_mtime_ns
            and int(cached["gt_mtime_ns"]) == os.stat(dataset.gt_path).st_mtime_ns
        )
    except (KeyError, OSError, ValueError):
        return False


def _batch_groups(
    indices: np.ndarray,
    batch_size: int,
    minimum_final_batch: int,
):
    """Yield deterministic batches without an undersized IncrementalPCA tail."""
    start = 0
    count = len(indices)
    while start < count:
        end = min(start + batch_size, count)
        remainder = count - end
        if 0 < remainder < minimum_final_batch:
            end = count
        yield indices[start:end]
        start = end


def _flatten_physical_patch_batch(
    padded: np.ndarray,
    positions: np.ndarray,
    sample_indices: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Extract CHW-flattened physical-band patches for selected samples."""
    margin = patch_size // 2
    bands = padded.shape[2]
    output = np.empty(
        (len(sample_indices), bands * patch_size * patch_size),
        dtype=np.float32,
    )
    for output_index, sample_index in enumerate(sample_indices):
        row, col = positions[int(sample_index)].astype(int)
        pr, pc = row + margin, col + margin
        patch = padded[
            pr - margin : pr + margin + 1,
            pc - margin : pc + margin + 1,
            :,
        ]
        output[output_index] = np.transpose(patch, (2, 0, 1)).reshape(-1)
    return output


def _fit_patch_pca(
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: GlobalSplit,
    positions: np.ndarray,
    stats: Dict[str, np.ndarray],
    component_count: int,
):
    """Fit and transform Patch-PCA incrementally using training pixels only."""
    physical = dataset.cube[:, :, : dataset.physical_bands].astype(
        np.float32,
        copy=False,
    )
    mean = np.asarray(stats["mean"][: dataset.physical_bands], dtype=np.float32)
    std = np.asarray(stats["std"][: dataset.physical_bands], dtype=np.float32)
    normalized = np.clip((physical - mean) / std, -3.0, 3.0).astype(
        np.float32,
        copy=False,
    )
    patch_size = dataset.encoder.patch_size
    margin = patch_size // 2
    padded = np.pad(
        normalized,
        ((margin, margin), (margin, margin), (0, 0)),
        mode="reflect",
    )
    del normalized

    batch_size = max(512, component_count)
    reducer = IncrementalPCA(
        n_components=component_count,
        whiten=False,
        batch_size=batch_size,
    )
    train_indices = np.asarray(global_split.train_indices, dtype=np.int64)
    print(
        "[representation:patch-pca] Fitting on "
        f"{len(train_indices)} training patches | input_dim="
        f"{_pca_input_dimension(config, dataset)} | components={component_count}"
    )
    for batch_indices in _batch_groups(
        train_indices,
        batch_size,
        component_count,
    ):
        reducer.partial_fit(
            _flatten_physical_patch_batch(
                padded,
                positions,
                batch_indices,
                patch_size,
            )
        )

    representation = np.empty(
        (len(positions), component_count),
        dtype=np.float32,
    )
    all_indices = np.arange(len(positions), dtype=np.int64)
    for batch_indices in _batch_groups(all_indices, batch_size, 1):
        representation[batch_indices] = reducer.transform(
            _flatten_physical_patch_batch(
                padded,
                positions,
                batch_indices,
                patch_size,
            )
        ).astype(np.float32)
    return reducer, representation


def get_pca_representation(
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: GlobalSplit,
) -> Dict[str, np.ndarray]:
    """Fit center-spectrum or patch PCA only on the global training pool."""
    path = _pca_cache_path(config, dataset)
    if _pca_cache_is_current(path, config, dataset, global_split):
        print(f"[representation:pca] Reusing cache: {path}")
        cached = np.load(path, allow_pickle=False)
        return {key: cached[key] for key in ["X", "y", "rows", "cols"]}

    positions, labels = labeled_positions_and_labels(dataset)
    stats = training_statistics(dataset, global_split)
    component_count = min(
        config.pca_component_count or dataset.encoder.latent_dim,
        _pca_input_dimension(config, dataset),
        len(global_split.train_indices) - 1,
    )
    if config.pca_input_mode == "patch":
        reducer, representation = _fit_patch_pca(
            config,
            dataset,
            global_split,
            positions,
            stats,
            component_count,
        )
    else:
        spectra = dataset.cube[
            positions[:, 0], positions[:, 1], : dataset.physical_bands
        ].astype(np.float32)
        standardized = ((spectra - stats["mean"]) / stats["std"]).astype(np.float32)
        reducer = PCA(
            n_components=component_count,
            whiten=False,
            random_state=config.seed,
        )
        reducer.fit(standardized[global_split.train_indices])
        representation = reducer.transform(standardized).astype(np.float32)
    result = {
        "X": representation,
        "y": labels.astype(np.int64),
        "rows": positions[:, 0].astype(np.int32),
        "cols": positions[:, 1].astype(np.int32),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        **result,
        pca_mean=reducer.mean_.astype(np.float32),
        pca_components=reducer.components_.astype(np.float32),
        pca_explained_variance_ratio=reducer.explained_variance_ratio_.astype(np.float32),
        normalization_mean=stats["mean"],
        normalization_std=stats["std"],
        cache_schema_version=np.asarray(CACHE_SCHEMA_VERSION, dtype=np.int64),
        dataset_name=np.asarray(dataset.name),
        global_split_hash=np.asarray(global_split.split_hash),
        seed=np.asarray(config.seed, dtype=np.int64),
        latent_dim=np.asarray(component_count, dtype=np.int64),
        pca_input_mode=np.asarray(config.pca_input_mode),
        pca_patch_size=np.asarray(
            dataset.encoder.patch_size if config.pca_input_mode == "patch" else 0,
            dtype=np.int64,
        ),
        data_mtime_ns=np.asarray(
            os.stat(dataset.raw_data_path).st_mtime_ns,
            dtype=np.int64,
        ),
        gt_mtime_ns=np.asarray(os.stat(dataset.gt_path).st_mtime_ns, dtype=np.int64),
    )
    print(f"[representation:pca] Saved {len(labels)} samples: {path}")
    return result


def get_representation(
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: Optional[GlobalSplit],
) -> Dict[str, np.ndarray]:
    """Select a representation without changing the full VAE code path."""
    if config.representation_mode == "vae":
        vae = load_vae(config, dataset, global_split)
        return get_latents(config, dataset, vae, global_split)
    if global_split is None:
        raise ValueError("PCA ablation requires global_stratified_holdout.")
    return get_pca_representation(config, dataset, global_split)
