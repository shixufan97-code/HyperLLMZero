# -*- coding: utf-8 -*-
"""VAE loading and latent-cache stage, preserving the legacy implementation."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from config import CACHE_SCHEMA_VERSION, PipelineConfig
from datasets.loader import DatasetBundle
from datasets.protocol import GlobalSplit, training_statistics
from stages.encoders import build_encoder

def load_vae(
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: Optional[GlobalSplit] = None,
) -> nn.Module:
    if not os.path.exists(config.vae_weight_path):
        raise FileNotFoundError(
            f"VAE weight not found: {config.vae_weight_path}. "
            "Run main.py with --train-vae --prepare-only first."
        )
    model = build_encoder(dataset.encoder).to(config.device)
    state_file = torch.load(config.vae_weight_path, map_location=config.device, weights_only=False)
    metadata = state_file.get("config") if isinstance(state_file, dict) else None
    if metadata is None:
        metadata_path = config.vae_weight_path.replace("_state.pth", "_metadata.json")
        if os.path.isfile(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as stream:
                metadata = json.load(stream)
    if metadata is None:
        name = os.path.basename(config.vae_weight_path).replace("_state.pth", "_checkpoint.pth")
        companion = os.path.join(os.path.dirname(config.vae_weight_path), name)
        if os.path.exists(companion):
            checkpoint = torch.load(companion, map_location="cpu", weights_only=False)
            metadata = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    if metadata is not None:
        proto_weight = float(metadata.get("proto_margin_loss_weight", 0.0))
        if abs(proto_weight) > 1e-12:
            raise RuntimeError(f"VAE proto_margin_loss_weight must be 0, got {proto_weight}.")
        print(
            "[vae] Unsupervised geometry confirmed: "
            f"proto={proto_weight}, train_sample_ratio={metadata.get('train_sample_ratio', 'unknown')}"
        )
    if config.data_protocol == "global_stratified_holdout":
        if global_split is None:
            raise ValueError("Global protocol requires a GlobalSplit.")
        if metadata is None:
            raise RuntimeError("Stage-2 VAE checkpoint metadata is missing.")
        expected_hash = str(metadata.get("global_split_hash", ""))
        if expected_hash != global_split.split_hash:
            raise RuntimeError(
                "VAE weight/global split mismatch: "
                f"weight={expected_hash or 'missing'}, "
                f"current={global_split.split_hash}."
            )
        if str(metadata.get("dataset_name", "")) != dataset.name:
            raise RuntimeError("VAE weight belongs to a different dataset.")
    state = (
        state_file["model_state_dict"]
        if isinstance(state_file, dict) and "model_state_dict" in state_file
        else state_file
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def build_patch(
    padded: np.ndarray,
    row: int,
    col: int,
    height: int,
    width: int,
    patch_size: int,
    append_xy_channels: bool,
) -> np.ndarray:
    margin = patch_size // 2
    pr, pc = row + margin, col + margin
    patch = padded[
        pr - margin : pr + margin + 1,
        pc - margin : pc + margin + 1,
        :,
    ]
    row_values = np.linspace(
        2 * (row - margin) / height - 1,
        2 * (row + margin) / height - 1,
        patch_size,
        dtype=np.float32,
    )
    col_values = np.linspace(
        2 * (col - margin) / width - 1,
        2 * (col + margin) / width - 1,
        patch_size,
        dtype=np.float32,
    )
    if append_xy_channels:
        yy, xx = np.meshgrid(row_values, col_values, indexing="ij")
        patch = np.concatenate([patch, xx[..., None], yy[..., None]], axis=-1)
    return np.transpose(patch, (2, 0, 1)).astype(np.float32, copy=False)


def cache_is_current(
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: Optional[GlobalSplit] = None,
) -> bool:
    if config.force_latent_cache or not os.path.exists(config.latent_cache_path):
        return False
    try:
        cache = np.load(config.latent_cache_path, allow_pickle=True)
        base_valid = bool(
            int(cache["cache_schema_version"]) == CACHE_SCHEMA_VERSION
            and int(cache["vae_weight_mtime_ns"]) == os.stat(config.vae_weight_path).st_mtime_ns
            and int(cache["data_mtime_ns"]) == os.stat(dataset.raw_data_path).st_mtime_ns
            and int(cache["gt_mtime_ns"]) == os.stat(dataset.gt_path).st_mtime_ns
        )
        if not base_valid:
            return False
        if config.data_protocol == "legacy_per_group":
            return True
        if global_split is None:
            return False
        return bool(
            str(cache["dataset_name"].item()) == dataset.name
            and str(cache["data_protocol"].item()) == config.data_protocol
            and str(cache["global_split_hash"].item()) == global_split.split_hash
            and str(cache["encoder_type"].item()) == dataset.encoder.type
            and int(cache["physical_bands"]) == dataset.physical_bands
            and int(cache["latent_dim"]) == dataset.encoder.latent_dim
            and int(cache["patch_size"]) == dataset.encoder.patch_size
        )
    except (KeyError, OSError, ValueError):
        return False


def get_latents(
    config: PipelineConfig,
    dataset: DatasetBundle,
    vae: nn.Module,
    global_split: Optional[GlobalSplit] = None,
) -> Dict[str, np.ndarray]:
    if cache_is_current(config, dataset, global_split):
        print(f"[latent] Reusing cache: {config.latent_cache_path}")
        cache = np.load(config.latent_cache_path)
        return {key: cache[key] for key in ["X", "y", "rows", "cols"]}

    print("[latent] Extracting pooled VAE mu...")
    raw = dataset.cube
    gt = dataset.labels
    if config.data_protocol == "global_stratified_holdout":
        if global_split is None:
            raise ValueError("Global protocol requires a GlobalSplit for latent extraction.")
        stats = training_statistics(dataset, global_split)
    else:
        stats = dataset.statistics
    norm = np.clip((raw - stats["mean"]) / stats["std"], -3.0, 3.0)
    margin = dataset.encoder.patch_size // 2
    padded = np.pad(norm, ((margin, margin), (margin, margin), (0, 0)), mode="reflect")
    valid_mask = ~np.isin(gt, np.asarray(dataset.ignored_labels, dtype=np.int64))
    positions = np.argwhere(valid_mask)
    raw_labels = gt[positions[:, 0], positions[:, 1]]
    labels = dataset.encode_raw_labels(raw_labels)
    latent_parts: List[np.ndarray] = []
    patches: List[np.ndarray] = []
    processed = 0

    def encode_batch() -> None:
        nonlocal processed
        if not patches:
            return
        tensor = torch.tensor(np.stack(patches), device=config.device).unsqueeze(1)
        with torch.no_grad():
            mu, _ = vae.encode(tensor)
        latent_parts.append(mu.cpu().numpy().astype(np.float32))
        processed += len(patches)
        patches.clear()
        if processed % (config.extraction_batch_size * 100) == 0:
            print(f"[latent] {processed}/{len(positions)}")

    for row, col in positions:
        patches.append(
            build_patch(
                padded,
                int(row),
                int(col),
                raw.shape[0],
                raw.shape[1],
                dataset.encoder.patch_size,
                dataset.encoder.append_xy_channels,
            )
        )
        if len(patches) == config.extraction_batch_size:
            encode_batch()
    encode_batch()

    result = {
        "X": np.concatenate(latent_parts),
        "y": labels.astype(np.int64),
        "rows": positions[:, 0].astype(np.int32),
        "cols": positions[:, 1].astype(np.int32),
    }
    os.makedirs(os.path.dirname(config.latent_cache_path), exist_ok=True)
    np.savez_compressed(
        config.latent_cache_path,
        **result,
        cache_schema_version=np.array(CACHE_SCHEMA_VERSION, dtype=np.int64),
        vae_weight_mtime_ns=np.array(os.stat(config.vae_weight_path).st_mtime_ns, dtype=np.int64),
        data_mtime_ns=np.array(os.stat(dataset.raw_data_path).st_mtime_ns, dtype=np.int64),
        gt_mtime_ns=np.array(os.stat(dataset.gt_path).st_mtime_ns, dtype=np.int64),
        dataset_name=np.asarray(dataset.name),
        data_protocol=np.asarray(config.data_protocol),
        global_split_hash=np.asarray(
            global_split.split_hash if global_split is not None else "legacy"
        ),
        encoder_type=np.asarray(dataset.encoder.type),
        physical_bands=np.asarray(dataset.physical_bands, dtype=np.int64),
        latent_dim=np.asarray(dataset.encoder.latent_dim, dtype=np.int64),
        patch_size=np.asarray(dataset.encoder.patch_size, dtype=np.int64),
        normalization_mean=stats["mean"],
        normalization_std=stats["std"],
    )
    print(f"[latent] Saved {processed} samples: {config.latent_cache_path}")
    return result
