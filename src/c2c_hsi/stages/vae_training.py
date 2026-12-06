# -*- coding: utf-8 -*-
"""Dataset-level VAE training on the global training pool only."""

from __future__ import annotations

import os
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, get_worker_info

from config import PipelineConfig, set_seed
from datasets.loader import DatasetBundle
from datasets.protocol import (
    GlobalSplit,
    VAESplit,
    get_or_create_vae_split,
    labeled_positions_and_labels,
    training_statistics,
)
from stages.encoders import build_encoder


class SpectralPatchDataset(Dataset):
    def __init__(
        self,
        dataset: DatasetBundle,
        sample_indices: Sequence[int],
        padded_cube: np.ndarray,
        augment: bool,
        seed: int,
    ) -> None:
        self.dataset = dataset
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.positions, self.internal_labels = labeled_positions_and_labels(dataset)
        self.margin = dataset.encoder.patch_size // 2
        self.padded = padded_cube
        self.augment = augment
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.worker_seed = None
        self.worker_rng = None

    def __len__(self) -> int:
        return len(self.sample_indices)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample_index = int(self.sample_indices[index])
        row, col = self.positions[sample_index].astype(int)
        margin = self.margin
        patch_size = self.dataset.encoder.patch_size
        pr, pc = row + margin, col + margin
        patch = self.padded[
            pr - margin : pr + margin + 1,
            pc - margin : pc + margin + 1,
            :,
        ]
        if self.augment:
            worker = get_worker_info()
            if worker is None:
                rng = self.rng
            else:
                # DataLoader derives worker.seed from its seeded generator.
                # Recreate the local generator only when a new worker/epoch seed
                # is assigned, keeping augmentation reproducible with workers too.
                if self.worker_seed != worker.seed:
                    self.worker_seed = worker.seed
                    self.worker_rng = np.random.default_rng(worker.seed)
                rng = self.worker_rng
            patch = np.rot90(patch, k=rng.integers(0, 4), axes=(0, 1))
            if rng.random() > 0.5:
                patch = np.flipud(patch)
            if rng.random() > 0.5:
                patch = np.fliplr(patch)

        if self.dataset.encoder.append_xy_channels:
            height, width = self.dataset.labels.shape
            row_values = np.linspace(
                2 * (row - margin) / height - 1.0,
                2 * (row + margin) / height - 1.0,
                patch_size,
                dtype=np.float32,
            )
            col_values = np.linspace(
                2 * (col - margin) / width - 1.0,
                2 * (col + margin) / width - 1.0,
                patch_size,
                dtype=np.float32,
            )
            yy, xx = np.meshgrid(row_values, col_values, indexing="ij")
            patch = np.concatenate(
                [patch, xx[..., None], yy[..., None]],
                axis=-1,
            )
        patch = np.ascontiguousarray(np.transpose(patch, (2, 0, 1)))
        tensor = torch.from_numpy(patch).unsqueeze(0).float()
        label = torch.tensor(self.internal_labels[sample_index], dtype=torch.long)
        return tensor, label


def vae_loss(
    model: torch.nn.Module,
    x: torch.Tensor,
    physical_bands: int,
    config: PipelineConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    x_rec, _z, mu, _logvar = model.forward_maps(x)
    source = x[:, 0] if x.ndim == 5 else x
    reconstruction = x_rec[:, 0] if x_rec.ndim == 5 else x_rec
    recon = F.l1_loss(
        reconstruction[:, :physical_bands],
        source[:, :physical_bands],
    )
    source_spectrum = source[:, :physical_bands].mean(dim=(2, 3))
    reconstruction_spectrum = reconstruction[:, :physical_bands].mean(dim=(2, 3))
    spectral = F.l1_loss(reconstruction_spectrum, source_spectrum)
    pooled_mu = mu.mean(dim=(2, 3))
    std = torch.sqrt(pooled_mu.var(dim=0, unbiased=False) + 1e-4)
    variance = F.relu(1.0 - std).mean()
    proto = pooled_mu.new_tensor(0.0)
    loss = (
        config.vae_recon_loss_weight * recon
        + config.vae_spectral_loss_weight * spectral
        + config.vae_variance_loss_weight * variance
        + config.vae_proto_margin_loss_weight * proto
    )
    return loss, {
        "loss": float(loss.detach().cpu()),
        "recon": float(recon.detach().cpu()),
        "spec": float(spectral.detach().cpu()),
        "proto": float(proto.detach().cpu()),
        "var": float(variance.detach().cpu()),
        "mu_std": float(pooled_mu.std().detach().cpu()),
    }


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    dataset: DatasetBundle,
    config: PipelineConfig,
    optimizer: torch.optim.Optimizer = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: Dict[str, float] = {}
    sample_count = 0
    for x, _labels in loader:
        x = x.to(config.device, non_blocking=True)
        with torch.set_grad_enabled(training):
            loss, parts = vae_loss(model, x, dataset.physical_bands, config)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.vae_grad_clip_norm,
                )
                optimizer.step()
        batch_size = x.size(0)
        sample_count += batch_size
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + value * batch_size
    return {
        key: value / max(1, sample_count) for key, value in totals.items()
    }


def checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    dataset: DatasetBundle,
    config: PipelineConfig,
    global_split: GlobalSplit,
    vae_split: VAESplit,
) -> Dict[str, object]:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
        "config": {
            "dataset_name": dataset.name,
            "encoder_type": dataset.encoder.type,
            "bands": dataset.encoder.model_bands,
            "physical_bands": dataset.physical_bands,
            "hidden_dim": dataset.encoder.latent_dim,
            "patch_size": dataset.encoder.patch_size,
            "normalization": dataset.normalization,
            "data_protocol": config.data_protocol,
            "global_split_hash": global_split.split_hash,
            "global_test_ratio": config.global_test_ratio,
            "vae_val_ratio": config.vae_val_ratio,
            "vae_train_samples": len(vae_split.train_indices),
            "vae_val_samples": len(vae_split.val_indices),
            "train_sample_ratio": 1.0,
            "recon_loss_weight": config.vae_recon_loss_weight,
            "spectral_loss_weight": config.vae_spectral_loss_weight,
            "variance_loss_weight": config.vae_variance_loss_weight,
            "proto_margin_loss_weight": config.vae_proto_margin_loss_weight,
        },
    }


def companion_checkpoint_path(state_path: str) -> str:
    if state_path.endswith("_state.pth"):
        return state_path[: -len("_state.pth")] + "_checkpoint.pth"
    stem, extension = os.path.splitext(state_path)
    return stem + "_checkpoint" + extension


def train_vae_encoder(
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: GlobalSplit,
) -> str:
    if config.data_protocol != "global_stratified_holdout":
        raise ValueError("New VAE training requires global_stratified_holdout.")
    if abs(config.vae_proto_margin_loss_weight) > 1e-12:
        raise ValueError("The stage-2 unsupervised VAE requires proto weight 0.0.")
    set_seed(config.seed)
    vae_split = get_or_create_vae_split(dataset, config, global_split)
    statistics = training_statistics(dataset, global_split)
    normalized = np.clip(
        (dataset.cube - statistics["mean"]) / statistics["std"],
        -3.0,
        3.0,
    ).astype(np.float32)
    margin = dataset.encoder.patch_size // 2
    padded_cube = np.pad(
        normalized,
        ((margin, margin), (margin, margin), (0, 0)),
        mode="reflect",
    )
    del normalized
    train_dataset = SpectralPatchDataset(
        dataset,
        vae_split.train_indices,
        padded_cube,
        augment=True,
        seed=config.seed,
    )
    val_dataset = SpectralPatchDataset(
        dataset,
        vae_split.val_indices,
        padded_cube,
        augment=False,
        seed=config.seed,
    )
    loader_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.vae_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.vae_num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.vae_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=config.vae_num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    model = build_encoder(dataset.encoder).to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.vae_learning_rate,
        weight_decay=config.vae_weight_decay,
    )
    os.makedirs(os.path.dirname(config.vae_weight_path), exist_ok=True)
    checkpoint_path = companion_checkpoint_path(config.vae_weight_path)
    last_state_path = config.vae_weight_path.replace("best", "last")
    last_checkpoint_path = companion_checkpoint_path(last_state_path)
    best_val = float("inf")
    print(
        f"[vae train] dataset={dataset.name} | train={len(train_dataset)} | "
        f"val={len(val_dataset)} | epochs={config.vae_epochs}"
    )
    for epoch in range(1, config.vae_epochs + 1):
        train_stats = run_epoch(model, train_loader, dataset, config, optimizer)
        with torch.no_grad():
            val_stats = run_epoch(model, val_loader, dataset, config)
        val_loss = val_stats["loss"]
        if val_loss < best_val:
            best_val = val_loss
            payload = checkpoint_payload(
                model,
                optimizer,
                epoch,
                best_val,
                dataset,
                config,
                global_split,
                vae_split,
            )
            torch.save(payload, checkpoint_path)
            torch.save(model.state_dict(), config.vae_weight_path)
        print(
            f"Epoch {epoch:03d}/{config.vae_epochs} | "
            f"train {train_stats['loss']:.4f} r {train_stats['recon']:.4f} "
            f"s {train_stats['spec']:.4f} | "
            f"val {val_stats['loss']:.4f} r {val_stats['recon']:.4f} "
            f"s {val_stats['spec']:.4f} | best {best_val:.4f}"
        )
    payload = checkpoint_payload(
        model,
        optimizer,
        config.vae_epochs,
        best_val,
        dataset,
        config,
        global_split,
        vae_split,
    )
    torch.save(payload, last_checkpoint_path)
    torch.save(model.state_dict(), last_state_path)
    print(f"[vae train] Best state: {config.vae_weight_path}")
    print(f"[vae train] Best checkpoint: {checkpoint_path}")
    return config.vae_weight_path
