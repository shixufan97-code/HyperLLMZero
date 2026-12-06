# -*- coding: utf-8 -*-
"""Iterative pseudo-label classifier stage, preserving the legacy implementation."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import PipelineConfig
from datasets.split import PairSplit

class LatentClassifier(nn.Module):
    def __init__(self, class_count: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, class_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

def balanced_indices(labels: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = []
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        if len(indices) > maximum:
            indices = rng.choice(indices, maximum, replace=False)
        output.append(indices)
    return np.concatenate(output)


def fit_classifier_once(
    x: np.ndarray,
    split: PairSplit,
    selected_mask: np.ndarray,
    selected_labels: np.ndarray,
    selected_weights: np.ndarray,
    candidate_labels: Sequence[int],
    epochs: int,
    config: PipelineConfig,
) -> LatentClassifier:
    selected_indices = np.where(selected_mask)[0]
    selected_local = balanced_indices(
        selected_labels[selected_indices],
        config.max_train_per_class,
        config.seed + 1,
    )
    unseen_local = selected_indices[selected_local]
    train_x = x[split.unseen_train][unseen_local]
    label_to_local = {
        int(label): index for index, label in enumerate(candidate_labels)
    }
    train_y = np.asarray(
        [label_to_local[int(label)] for label in selected_labels[unseen_local]],
        dtype=np.int64,
    )
    weights = selected_weights[unseen_local].astype(np.float32)
    dataset = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
        torch.tensor(weights, dtype=torch.float32),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.classifier_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    model = LatentClassifier(len(candidate_labels), x.shape[1]).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.classifier_lr)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y, batch_weight in loader:
            batch_x = batch_x.to(config.device)
            batch_y = batch_y.to(config.device)
            batch_weight = batch_weight.to(config.device)
            loss_each = F.cross_entropy(model(batch_x), batch_y, reduction="none")
            loss = (loss_each * batch_weight).sum() / batch_weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_probabilities(
    model: LatentClassifier,
    x: np.ndarray,
    config: PipelineConfig,
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, len(x), config.classifier_batch_size):
        tensor = torch.tensor(
            x[start : start + config.classifier_batch_size],
            device=config.device,
        )
        output.append(F.softmax(model(tensor), dim=1).cpu().numpy())
    return np.concatenate(output)


def predict(model: LatentClassifier, x: np.ndarray, config: PipelineConfig) -> np.ndarray:
    return predict_probabilities(model, x, config).argmax(axis=1)


def count_named_labels(
    labels: np.ndarray,
    mask: np.ndarray,
    candidate_labels: Sequence[int],
    internal_to_name: Dict[int, str],
) -> Dict[str, int]:
    return {
        internal_to_name[int(label)]: int(np.sum(labels[mask] == label))
        for label in candidate_labels
    }


def train_iterative_classifier(
    x: np.ndarray,
    split: PairSplit,
    cluster_working_x: np.ndarray,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    assignments: Sequence[Dict[str, Any]],
    config: PipelineConfig,
    internal_to_name: Dict[int, str],
    artifact_path: str = "",
) -> Tuple[LatentClassifier, Dict[str, Any]]:
    sample_count = len(split.unseen_train)
    selected_mask = np.zeros(sample_count, dtype=bool)
    selected_labels = np.full(sample_count, -1, dtype=np.int64)
    selected_weights = np.zeros(sample_count, dtype=np.float32)
    forced_seed_mask = np.zeros(sample_count, dtype=bool)
    forced_original_labels = np.full(sample_count, -1, dtype=np.int64)

    initial_cluster_rows = []
    for cluster, assignment in enumerate(assignments):
        seed_label = assignment.get("seed_label")
        if seed_label is None:
            continue
        members = np.where(cluster_ids == cluster)[0]
        distances = np.linalg.norm(
            cluster_working_x[members] - centers[cluster],
            axis=1,
        )
        is_forced = bool(assignment.get("forced_low_confidence", False))
        core_fraction = (
            config.forced_core_fraction
            if is_forced
            else config.initial_core_fraction
        )
        core_minimum = (
            config.forced_min_per_microcluster
            if is_forced
            else config.initial_min_per_microcluster
        )
        target = min(
            len(members),
            max(core_minimum, int(math.ceil(len(members) * core_fraction))),
        )
        core = members[np.argsort(distances)[:target]]
        selected_mask[core] = True
        selected_labels[core] = int(seed_label)
        if is_forced:
            forced_seed_mask[core] = True
            forced_original_labels[core] = int(seed_label)
            reliability_weight = config.forced_seed_weight
        else:
            reliability_weight = max(0.25, float(assignment["confidence"]))
        selected_weights[core] = reliability_weight
        initial_cluster_rows.append(
            {
                "cluster": assignment["cluster"],
                "seed_class": internal_to_name[int(seed_label)],
                "seed_count": int(len(core)),
                "llm_confidence": float(assignment["confidence"]),
                "seed_status": (
                    "FORCED_LOW_CONFIDENCE" if is_forced else "RELIABLE"
                ),
                "training_weight": float(reliability_weight),
                "supporting_evidence_count": int(
                    assignment["supporting_evidence_count"]
                ),
            }
        )

    candidate_labels = np.asarray(split.unseen_zero, dtype=np.int64)
    missing = [
        internal_to_name[int(label)]
        for label in candidate_labels
        if not np.any(selected_labels[selected_mask] == label)
    ]
    if missing:
        raise RuntimeError(
            "No initial pseudo-label seeds for unseen class(es): "
            + ", ".join(missing)
        )

    initial_counts = count_named_labels(
        selected_labels,
        selected_mask,
        candidate_labels,
        internal_to_name,
    )
    initial_selected_indices = np.where(selected_mask)[0].astype(np.int64)
    history = []
    round_new_indices = []
    round_corrected_indices = []
    previous_top = None
    last_top_probability = np.asarray([], dtype=np.float32)
    last_margin = np.asarray([], dtype=np.float32)
    expansion_rounds = config.iteration_rounds if config.classifier_enable_expansion else 0
    round_epochs = max(
        5,
        int(math.ceil(config.classifier_epochs / max(1, config.iteration_rounds))),
    )

    if not config.classifier_enable_expansion:
        print(f"[anchor-only] Fixed initial cores={selected_mask.sum()}; no expansion or relabeling.")

    for round_index in range(1, expansion_rounds + 1):
        model = fit_classifier_once(
            x,
            split,
            selected_mask,
            selected_labels,
            selected_weights,
            candidate_labels,
            round_epochs,
            config,
        )
        probabilities = predict_probabilities(
            model,
            x[split.unseen_train],
            config,
        )
        candidate_probabilities = probabilities
        order = np.argsort(candidate_probabilities, axis=1)[:, ::-1]
        top_local = order[:, 0]
        second_local = order[:, 1]
        top_labels = candidate_labels[top_local]
        top_probability = candidate_probabilities[
            np.arange(sample_count), top_local
        ]
        margin = top_probability - candidate_probabilities[
            np.arange(sample_count), second_local
        ]

        corrected_forced_indices = np.asarray([], dtype=np.int64)
        if previous_top is not None and np.any(forced_seed_mask):
            stable_forced = (
                forced_seed_mask
                & (top_labels == previous_top)
                & (top_probability >= config.iteration_probability_threshold)
                & (margin >= config.iteration_margin_threshold)
            )
            corrected_forced_indices = np.where(
                stable_forced & (selected_labels != top_labels)
            )[0]
            if len(corrected_forced_indices):
                selected_labels[corrected_forced_indices] = top_labels[
                    corrected_forced_indices
                ]
                selected_weights[corrected_forced_indices] = top_probability[
                    corrected_forced_indices
                ].astype(np.float32)

        new_indices = []
        for cluster, assignment in enumerate(assignments):
            cluster_mask = (cluster_ids == cluster) & (~selected_mask)
            eligible = (
                cluster_mask
                & (top_probability >= config.iteration_probability_threshold)
                & (margin >= config.iteration_margin_threshold)
            )
            seed_label = assignment.get("seed_label")
            if assignment["reliable_for_initialization"]:
                eligible &= top_labels == int(seed_label)
            else:
                if previous_top is None:
                    eligible &= False
                else:
                    eligible &= top_labels == previous_top

            candidates = np.where(eligible)[0]
            if len(candidates) == 0:
                continue
            add_limit = max(
                1,
                int(
                    math.ceil(
                        np.sum(cluster_ids == cluster)
                        * config.iteration_add_fraction
                    )
                ),
            )
            ranked = candidates[np.argsort(top_probability[candidates])[::-1]]
            new_indices.extend(ranked[:add_limit].tolist())

        new_indices_array = np.unique(
            np.asarray(new_indices, dtype=np.int64)
        )
        if len(new_indices_array):
            selected_mask[new_indices_array] = True
            selected_labels[new_indices_array] = top_labels[new_indices_array]
            selected_weights[new_indices_array] = (
                top_probability[new_indices_array].astype(np.float32)
            )

        microcluster_consensus = []
        for cluster, assignment in enumerate(assignments):
            members = np.where(cluster_ids == cluster)[0]
            values, counts = np.unique(
                top_labels[members],
                return_counts=True,
            )
            majority_label = int(values[np.argmax(counts)])
            microcluster_consensus.append(
                {
                    "cluster": assignment["cluster"],
                    "llm_predicted_class": assignment["predicted_class"],
                    "classifier_majority_class": internal_to_name[majority_label],
                    "classifier_consensus": float(counts.max() / counts.sum()),
                    "mean_top_probability": float(
                        top_probability[members].mean()
                    ),
                    "llm_classifier_agree": bool(
                        majority_label == int(assignment["predicted_label"])
                    ),
                }
            )
        round_row = {
            "round": round_index,
            "training_epochs": round_epochs,
            "added_count": int(len(new_indices_array)),
            "corrected_forced_seed_count": int(
                len(corrected_forced_indices)
            ),
            "selected_total": int(selected_mask.sum()),
            "selected_class_counts": count_named_labels(
                selected_labels,
                selected_mask,
                candidate_labels,
                internal_to_name,
            ),
            "microcluster_consensus": microcluster_consensus,
        }
        history.append(round_row)
        round_new_indices.append(new_indices_array.astype(np.int64))
        round_corrected_indices.append(corrected_forced_indices.astype(np.int64))
        print(
            f"[iteration {round_index}/{config.iteration_rounds}] "
            f"added={round_row['added_count']} | "
            f"forced_corrected={round_row['corrected_forced_seed_count']} | "
            f"selected={round_row['selected_total']}"
        )
        previous_top = top_labels.copy()
        last_top_probability = top_probability.astype(np.float32)
        last_margin = margin.astype(np.float32)
        if round_index >= 2 and len(new_indices_array) == 0:
            break

    final_model = fit_classifier_once(
        x,
        split,
        selected_mask,
        selected_labels,
        selected_weights,
        candidate_labels,
        config.classifier_epochs,
        config,
    )
    if artifact_path:
        def concatenate_rounds(
            arrays: Sequence[np.ndarray],
        ) -> Tuple[np.ndarray, np.ndarray]:
            offsets = [0]
            for array in arrays:
                offsets.append(offsets[-1] + len(array))
            concatenated = (
                np.concatenate(arrays).astype(np.int64)
                if offsets[-1]
                else np.asarray([], dtype=np.int64)
            )
            return concatenated, np.asarray(offsets, dtype=np.int64)

        new_indices_flat, new_indices_offsets = concatenate_rounds(
            round_new_indices
        )
        corrected_flat, corrected_offsets = concatenate_rounds(
            round_corrected_indices
        )
        final_selected_indices = np.where(selected_mask)[0].astype(np.int64)
        os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
        np.savez_compressed(
            artifact_path,
            initial_discovery_local_indices=initial_selected_indices,
            initial_global_indices=split.unseen_train[initial_selected_indices],
            initial_labels=selected_labels[initial_selected_indices],
            initial_weights=selected_weights[initial_selected_indices],
            round_new_discovery_local_indices=new_indices_flat,
            round_new_offsets=new_indices_offsets,
            round_corrected_discovery_local_indices=corrected_flat,
            round_corrected_offsets=corrected_offsets,
            final_discovery_local_indices=final_selected_indices,
            final_global_indices=split.unseen_train[final_selected_indices],
            final_labels=selected_labels[final_selected_indices],
            final_weights=selected_weights[final_selected_indices],
            last_top_labels=(
                previous_top.astype(np.int64)
                if previous_top is not None
                else np.asarray([], dtype=np.int64)
            ),
            last_top_probability=last_top_probability,
            last_margin=last_margin,
        )
    return final_model, {
        "classifier_scope": "unseen_classes_only",
        "classifier_enable_expansion": config.classifier_enable_expansion,
        "training_mode": "progressive_expansion" if config.classifier_enable_expansion else "anchor_only",
        "completed_expansion_rounds": len(history),
        "final_training_epochs": config.classifier_epochs,
        "initial_core_fraction": config.initial_core_fraction,
        "initial_microcluster_seeds": initial_cluster_rows,
        "initial_seed_count": int(sum(initial_counts.values())),
        "initial_seed_class_counts": initial_counts,
        "forced_initial_seed_count": int(forced_seed_mask.sum()),
        "rounds": history,
        "final_pseudo_label_count": int(selected_mask.sum()),
        "final_pseudo_label_class_counts": count_named_labels(
            selected_labels,
            selected_mask,
            candidate_labels,
            internal_to_name,
        ),
        "probability_threshold": config.iteration_probability_threshold,
        "margin_threshold": config.iteration_margin_threshold,
        "forced_seed_relabelled_count": int(
            np.sum(
                forced_seed_mask
                & (selected_labels != forced_original_labels)
            )
        ),
    }
