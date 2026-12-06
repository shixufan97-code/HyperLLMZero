# -*- coding: utf-8 -*-
"""Clustering, evidence cards, prompts, DeepSeek naming, and secondary clusters."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.mixture import GaussianMixture
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from config import PipelineConfig, jsonable
from datasets.loader import DatasetBundle
from datasets.split import PairSplit
from stages.llm_client import call_chat_json

def fit_clusters(
    x: np.ndarray,
    microcluster_count: int,
    pca_dim: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    effective_dim = min(pca_dim, x.shape[1], len(x) - 1)
    working_x = PCA(
        n_components=effective_dim,
        whiten=False,
        random_state=seed,
    ).fit_transform(x).astype(np.float32)
    # Keep the established 1e-5 setting for every normal fit.  A few small
    # secondary clusters in spectral-PCA ablations can be numerically
    # singular; retry only those failed fits with stronger regularization.
    model = None
    cluster_ids = None
    for reg_covar in (1e-5, 1e-4, 1e-3):
        candidate = GaussianMixture(
            n_components=microcluster_count,
            covariance_type="diag",
            n_init=10,
            reg_covar=reg_covar,
            random_state=seed,
        )
        try:
            candidate_ids = candidate.fit_predict(working_x).astype(np.int64)
        except ValueError:
            if reg_covar == 1e-3:
                raise
            continue
        model = candidate
        cluster_ids = candidate_ids
        if reg_covar != 1e-5:
            print(f"[gmm] Retried ill-conditioned fit with reg_covar={reg_covar:g}")
        break
    assert model is not None and cluster_ids is not None
    membership_confidence = model.predict_proba(working_x).max(axis=1).astype(np.float32)
    return (
        cluster_ids,
        model.means_.astype(np.float32),
        membership_confidence,
        working_x,
    )


def representative_indices(
    x: np.ndarray,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    count: int,
) -> Dict[int, np.ndarray]:
    result = {}
    for cluster in range(len(centers)):
        members = np.where(cluster_ids == cluster)[0]
        distances = np.linalg.norm(x[members] - centers[cluster], axis=1)
        ordered = members[np.argsort(distances)]
        target = min(count, len(ordered))
        if target == len(ordered):
            result[cluster] = ordered
            continue
        # Cover the cluster core through its 95th-distance percentile instead
        # of returning only nearly identical center samples.
        upper_rank = max(target - 1, int(round(0.95 * (len(ordered) - 1))))
        ranks = np.unique(np.linspace(0, upper_rank, target).round().astype(int))
        if len(ranks) < target:
            remaining = np.setdiff1d(np.arange(upper_rank + 1), ranks, assume_unique=True)
            ranks = np.sort(np.concatenate([ranks, remaining[: target - len(ranks)]]))
        result[cluster] = ordered[ranks[:target]]
    return result


def local_spectra(
    raw: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    physical_bands: int,
) -> np.ndarray:
    curves = []
    for row, col in zip(rows.astype(int), cols.astype(int)):
        r0, r1 = max(0, row - 1), min(raw.shape[0], row + 2)
        c0, c1 = max(0, col - 1), min(raw.shape[1], col + 2)
        curves.append(raw[r0:r1, c0:c1, :physical_bands].mean(axis=(0, 1)))
    return np.stack(curves).astype(np.float32)


def band_values(
    curve: np.ndarray,
    low: float,
    high: float,
    wavelengths: np.ndarray,
) -> np.ndarray:
    return curve[(wavelengths >= low) & (wavelengths <= high)]


def spectral_features(
    curve: np.ndarray,
    wavelengths: np.ndarray,
) -> Dict[str, float]:
    eps = 1e-8
    low, high = np.percentile(curve, [1.0, 99.0])
    normalized = np.clip((curve - low) / (high - low + eps), 0.0, 1.0)

    green_peak = float(band_values(normalized, 520, 560, wavelengths).max())
    red = band_values(curve, 660, 690, wavelengths)
    red_normalized = band_values(normalized, 660, 690, wavelengths)
    nir = band_values(curve, 760, 900, wavelengths)
    nir_normalized = band_values(normalized, 760, 900, wavelengths)
    red_mean = float(red.mean())
    nir_mean_raw = float(nir.mean())
    visible_mean_raw = float(band_values(curve, 450, 680, wavelengths).mean())
    green_mean_raw = float(band_values(curve, 520, 560, wavelengths).mean())

    # A short edge-padded moving average suppresses single-band derivative
    # spikes, which otherwise force several unrelated clusters to the same
    # red-edge position.
    smoothing_width = 7
    padded = np.pad(
        normalized,
        (smoothing_width // 2, smoothing_width // 2),
        mode="edge",
    )
    smoothed = np.convolve(
        padded,
        np.ones(smoothing_width, dtype=np.float32) / smoothing_width,
        mode="valid",
    )
    derivative = np.gradient(smoothed, wavelengths)
    red_edge_mask = (wavelengths >= 680) & (wavelengths <= 760)
    red_edge_indices = np.where(red_edge_mask)[0]
    red_edge_index = int(red_edge_indices[np.argmax(derivative[red_edge_mask])])

    red_edge_low = float(band_values(curve, 670, 690, wavelengths).mean())
    red_edge_mid = float(band_values(curve, 710, 725, wavelengths).mean())
    red_edge_high = float(band_values(curve, 740, 760, wavelengths).mean())

    features = {
        "green_peak": green_peak,
        "red_absorption": float(green_peak - red_normalized.min()),
        "vegetation_strength": float(
            np.clip((nir_mean_raw - red_mean) / (nir_mean_raw + red_mean + eps), -1.0, 1.0)
        ),
        "red_edge_position": float(wavelengths[red_edge_index]),
        "red_edge_slope": float(derivative[red_edge_index]),
        "nir_mean": float(nir_normalized.mean()),
        "nir_red_ratio": float(nir_mean_raw / (red_mean + eps)),
        "visible_mean_raw": visible_mean_raw,
        "green_mean_raw": green_mean_raw,
        "red_mean_raw": red_mean,
        "red_edge_mid_raw": red_edge_mid,
        "nir_mean_raw": nir_mean_raw,
        "nir_visible_ratio": float(nir_mean_raw / (visible_mean_raw + eps)),
        "green_red_contrast": float(
            (green_mean_raw - red_mean)
            / (abs(green_mean_raw) + abs(red_mean) + eps)
        ),
        "red_edge_contrast": float(
            (red_edge_high - red_edge_low)
            / (abs(red_edge_high) + abs(red_edge_low) + eps)
        ),
    }
    # Some sensors (including ROSIS/PaviaU) end well before 970 nm.  Keep the
    # existing LongKou feature when all three windows exist, and omit it rather
    # than manufacturing NaNs for sensors that do not observe those bands.
    left = band_values(curve, 920, 940, wavelengths)
    right = band_values(curve, 990, 1000, wavelengths)
    absorption = band_values(curve, 960, 980, wavelengths)
    if len(left) and len(right) and len(absorption):
        left_shoulder = float(left.mean())
        right_shoulder = float(right.mean())
        absorption_band = float(absorption.mean())
        continuum_970 = left_shoulder + (970.0 - 930.0) / (995.0 - 930.0) * (
            right_shoulder - left_shoulder
        )
        features["water_absorption_970"] = float(
            np.clip(
                (continuum_970 - absorption_band) / (abs(continuum_970) + eps),
                -1.0,
                1.0,
            )
        )
    return features


def representative_stability(
    curves: np.ndarray,
    membership_confidence: np.ndarray,
) -> Dict[str, Any]:
    low = np.percentile(curves, 1.0, axis=1, keepdims=True)
    high = np.percentile(curves, 99.0, axis=1, keepdims=True)
    normalized = np.clip((curves - low) / (high - low + 1e-8), 0.0, 1.0)
    median_curve = np.median(normalized, axis=0)
    denominator = (
        np.linalg.norm(normalized, axis=1) * np.linalg.norm(median_curve) + 1e-8
    )
    cosine = np.clip((normalized @ median_curve) / denominator, -1.0, 1.0)
    angles = np.degrees(np.arccos(cosine))

    return {
        "representative_count": int(len(curves)),
        "spectral_variability": round(float(normalized.std(axis=0).mean()), 6),
        "spectral_angle_mean_deg": round(float(angles.mean()), 4),
        "spectral_angle_p90_deg": round(float(np.percentile(angles, 90)), 4),
        "gmm_assignment_confidence_mean": round(
            float(membership_confidence.mean()), 6
        ),
        "gmm_assignment_confidence_p10": round(
            float(np.percentile(membership_confidence, 10)), 6
        ),
    }


def build_cluster_cards(
    discovery_global: np.ndarray,
    cache: Dict[str, np.ndarray],
    raw: np.ndarray,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    membership_confidence: np.ndarray,
    representatives: Dict[int, np.ndarray],
    dataset: DatasetBundle,
    cluster_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    cards = []
    for cluster in range(len(centers)):
        members = np.where(cluster_ids == cluster)[0]
        representative_global = discovery_global[representatives[cluster]]
        curves = local_spectra(
            raw,
            cache["rows"][representative_global],
            cache["cols"][representative_global],
            dataset.physical_bands,
        )
        curve = np.median(curves, axis=0)
        stability = representative_stability(
            curves,
            membership_confidence[representatives[cluster]],
        )
        cards.append(
            {
                "cluster": (
                    cluster_names[cluster]
                    if cluster_names is not None
                    else f"cluster{cluster}"
                ),
                "size": int(len(members)),
                "_spectral_features": {
                    key: round(float(value), 6)
                    for key, value in spectral_features(
                        curve,
                        dataset.wavelengths,
                    ).items()
                },
                "cluster_stability": stability,
            }
        )
    return cards


SPECTRAL_FEATURE_DEFINITIONS = {
    "vegetation_strength": "raw-derived relative NIR-red contrast",
    "red_absorption": (
        "within-spectrum scaled green peak minus red minimum; relative shape only"
    ),
    "nir_red_ratio": "raw-derived NIR mean divided by red mean",
    "visible_mean_raw": "original-scale mean response from 450-680 nm",
    "green_mean_raw": "original-scale mean response from 520-560 nm",
    "red_mean_raw": "original-scale mean response from 660-690 nm",
    "red_edge_mid_raw": "original-scale mean response from 710-725 nm",
    "nir_mean_raw": (
        "original-scale mean response over sensor bands overlapping 760-900 nm"
    ),
    "nir_visible_ratio": "raw-derived NIR mean divided by visible mean",
    "green_red_contrast": "raw-derived relative contrast between green and red means",
    "red_edge_contrast": (
        "raw-derived relative contrast between 740-760 and 670-690 nm"
    ),
    "green_peak": "within-spectrum scaled green-region peak; relative shape only",
}

FIXED_SPECTRAL_FEATURES = (
    "green_mean_raw",
    "red_mean_raw",
    "red_edge_mid_raw",
    "nir_mean_raw",
)


def relative_level(position: float) -> str:
    if position >= 0.80:
        return "very_high"
    if position >= 0.60:
        return "high"
    if position > 0.40:
        return "medium"
    if position > 0.20:
        return "low"
    return "very_low"


def add_discriminative_spectral_evidence(
    cards: List[Dict[str, Any]],
    maximum_features: int = 9,
) -> List[str]:
    feature_matrix = {
        key: np.asarray(
            [
                card["cluster_stability"]["spectral_variability"]
                if key == "spectral_variability"
                else card["_spectral_features"][key]
                for card in cards
            ],
            dtype=np.float64,
        )
        for key in SPECTRAL_FEATURE_DEFINITIONS
    }
    spread_scores = {}
    for key, values in feature_matrix.items():
        robust_scale = np.median(np.abs(values - np.median(values))) + 1e-6
        spread_scores[key] = float((values.max() - values.min()) / robust_scale)
    fixed = [key for key in FIXED_SPECTRAL_FEATURES if key in feature_matrix]
    dynamic = sorted(
        (key for key in feature_matrix if key not in fixed),
        key=lambda key: spread_scores[key],
        reverse=True,
    )[: max(0, maximum_features - len(fixed))]
    selected = fixed + dynamic

    for card_index, card in enumerate(cards):
        evidence = {}
        for key in selected:
            values = feature_matrix[key]
            value = float(values[card_index])
            descending = np.argsort(values)[::-1]
            rank = int(np.where(descending == card_index)[0][0]) + 1
            position = float(
                (value - values.min()) / (values.max() - values.min() + 1e-8)
            )
            evidence[key] = {
                "value": round(value, 6),
                "rank_high_to_low": f"{rank}/{len(cards)}",
                "relative_level": relative_level(position),
            }
        card["spectral_evidence"] = evidence
        del card["_spectral_features"]
    return selected


def build_latent_relations(
    x: np.ndarray,
    labels: np.ndarray,
    split: PairSplit,
    discovery_x: np.ndarray,
    cluster_ids: np.ndarray,
    dataset: DatasetBundle,
    cluster_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    prototypes = []
    for label in np.unique(labels[split.seen_train]):
        class_x = x[split.seen_train][labels[split.seen_train] == label]
        center = class_x.mean(axis=0)
        scale = float(
            np.median(np.linalg.norm(class_x - center, axis=1)) + 1e-6
        )
        prototypes.append((int(label), center, scale))

    cluster_centers = np.stack(
        [
            discovery_x[cluster_ids == cluster].mean(axis=0)
            for cluster in range(int(cluster_ids.max()) + 1)
        ]
    )
    pairwise = np.linalg.norm(
        cluster_centers[:, None, :] - cluster_centers[None, :, :],
        axis=2,
    )
    nonzero = pairwise[pairwise > 0]
    pair_scale = float(np.median(nonzero)) if len(nonzero) else 1.0

    relations = []
    for cluster, center in enumerate(cluster_centers):
        seen_rows = sorted(
            [
                {
                    "class": dataset.internal_to_name[label],
                    "relative_distance": round(
                        float(np.linalg.norm(center - prototype) / scale),
                        4,
                    ),
                }
                for label, prototype, scale in prototypes
            ],
            key=lambda row: row["relative_distance"],
        )[:3]
        nearest_clusters = np.argsort(pairwise[cluster])[1:3]
        relations.append(
            {
                "nearest_seen_classes": seen_rows,
                "nearest_microclusters": [
                    {
                        "cluster": (
                            cluster_names[int(other)]
                            if cluster_names is not None
                            else f"cluster{int(other)}"
                        ),
                        "relative_distance": round(
                            float(pairwise[cluster, other] / (pair_scale + 1e-8)),
                            4,
                        ),
                    }
                    for other in nearest_clusters
                ],
            }
        )
    return relations


def component_shape_metrics(mask: np.ndarray) -> Dict[str, Any]:
    labeled, component_count = ndimage.label(
        mask,
        structure=np.ones((3, 3), dtype=np.int8),
    )
    counts = np.bincount(labeled.ravel())[1:]
    if len(counts) == 0:
        return {
            "connected_component_count": 0,
            "largest_component_ratio": 0.0,
            "fragmentation_per_1000_pixels": 0.0,
            "weighted_elongation": 0.0,
            "weighted_compactness": 0.0,
            "largest_component_bbox_fill": 0.0,
        }

    order = np.argsort(counts)[::-1]
    total = float(counts.sum())
    elongations = []
    compactness_values = []
    weights = []
    largest_bbox_fill = 0.0
    for rank, component_index in enumerate(order[:20]):
        component_label = int(component_index + 1)
        component = labeled == component_label
        coordinates = np.argwhere(component)
        area = float(len(coordinates))
        if len(coordinates) >= 3:
            covariance = np.cov(coordinates, rowvar=False)
            eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
            elongation = float(
                np.sqrt((eigenvalues[0] + 1e-6) / (eigenvalues[1] + 1e-6))
            )
        else:
            elongation = 1.0
        boundary = component & (~ndimage.binary_erosion(component))
        perimeter = float(boundary.sum())
        compactness = float(
            np.clip(4.0 * np.pi * area / (perimeter * perimeter + 1e-8), 0.0, 1.0)
        )
        if rank == 0:
            row_span = coordinates[:, 0].max() - coordinates[:, 0].min() + 1
            col_span = coordinates[:, 1].max() - coordinates[:, 1].min() + 1
            largest_bbox_fill = float(area / (row_span * col_span))
        elongations.append(elongation)
        compactness_values.append(compactness)
        weights.append(area)

    return {
        "connected_component_count": int(component_count),
        "largest_component_ratio": round(float(counts.max() / total), 4),
        "fragmentation_per_1000_pixels": round(
            float(component_count * 1000.0 / total), 4
        ),
        "weighted_elongation": round(
            float(np.average(elongations, weights=weights)), 4
        ),
        "weighted_compactness": round(
            float(np.average(compactness_values, weights=weights)), 4
        ),
        "largest_component_bbox_fill": round(largest_bbox_fill, 4),
    }


def build_spatial_relations(
    image_shape: Tuple[int, int],
    discovery_global: np.ndarray,
    cache: Dict[str, np.ndarray],
    cluster_ids: np.ndarray,
) -> List[Dict[str, Any]]:
    output = []
    rows = cache["rows"][discovery_global].astype(int)
    cols = cache["cols"][discovery_global].astype(int)
    for cluster in range(int(cluster_ids.max()) + 1):
        members = cluster_ids == cluster
        mask = np.zeros(image_shape, dtype=bool)
        mask[rows[members], cols[members]] = True
        output.append(component_shape_metrics(mask))
    return output


def prepare_cluster_cards(
    discovery_global: np.ndarray,
    all_x: np.ndarray,
    cache: Dict[str, np.ndarray],
    raw: np.ndarray,
    split: PairSplit,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    membership_confidence: np.ndarray,
    representative_space_x: np.ndarray,
    config: PipelineConfig,
    dataset: DatasetBundle,
    cluster_names: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Build the same spectral/latent/spatial evidence template for any partition."""
    representatives = representative_indices(
        representative_space_x,
        cluster_ids,
        centers,
        config.representative_count,
    )
    cards = build_cluster_cards(
        discovery_global,
        cache,
        raw,
        cluster_ids,
        centers,
        membership_confidence,
        representatives,
        dataset,
        cluster_names,
    )
    selected_spectral_features = add_discriminative_spectral_evidence(cards)
    latent_relations = build_latent_relations(
        all_x,
        cache["y"],
        split,
        all_x[discovery_global],
        cluster_ids,
        dataset,
        cluster_names,
    )
    spatial_relations = build_spatial_relations(
        raw.shape[:2],
        discovery_global,
        cache,
        cluster_ids,
    )
    for index, card in enumerate(cards):
        stability = card.pop("cluster_stability")
        card["spectral_evidence"]["representative_reliability"] = {
            "representative_count": stability["representative_count"],
            "spectral_variability": stability["spectral_variability"],
            "spectral_angle_p90_deg": stability["spectral_angle_p90_deg"],
        }
        card["latent_relation"] = {
            **latent_relations[index],
            "gmm_assignment_confidence_mean": stability[
                "gmm_assignment_confidence_mean"
            ],
        }
        card["spatial_structure"] = spatial_relations[index]
    return cards, selected_spectral_features


RAW_MEAN_PROTOTYPE_EVIDENCE_NAMES = ("raw_spectral_prototype",)
STRUCTURED_EVIDENCE_NAMES = (
    "spectral",
    "latent_relation",
    "spatial_structure",
)


def evidence_names_for_mode(evidence_mode: str) -> Tuple[str, ...]:
    if evidence_mode == "structured_card":
        return STRUCTURED_EVIDENCE_NAMES
    if evidence_mode == "raw_mean_prototype":
        return RAW_MEAN_PROTOTYPE_EVIDENCE_NAMES
    raise ValueError(f"Unknown evidence_mode: {evidence_mode}")


def prepare_raw_mean_prototypes(
    discovery_global: np.ndarray,
    cache: Dict[str, np.ndarray],
    raw: np.ndarray,
    cluster_ids: np.ndarray,
    config: PipelineConfig,
    dataset: DatasetBundle,
    cluster_names: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Minimal conventional cluster prototypes for the full card ablation.

    This deliberately keeps only cluster size and one uniformly sampled mean raw
    spectrum.  It excludes representative spectra, within-cluster variability,
    engineered spectral indices, latent relations, spatial morphology, and
    reliability metadata so that it removes the whole evidence-card construction
    module without replacing it with the legacy three-view spectral mini-card.
    """
    band_indices = np.unique(
        np.linspace(
            0,
            dataset.physical_bands - 1,
            config.raw_mean_band_count,
        ).round().astype(np.int64)
    )
    prototypes: List[Dict[str, Any]] = []
    for cluster in range(int(cluster_ids.max()) + 1):
        members = np.where(cluster_ids == cluster)[0]
        member_global = discovery_global[members]
        member_curves = raw[
            cache["rows"][member_global].astype(int),
            cache["cols"][member_global].astype(int),
            : dataset.physical_bands,
        ].astype(np.float32)
        mean_curve = member_curves.mean(axis=0)
        sampled_mean = [
            {
                "band_index": int(index),
                "wavelength_nm": round(float(dataset.wavelengths[index]), 3),
                "value": round(float(mean_curve[index]), 6),
            }
            for index in band_indices
        ]
        prototypes.append(
            {
                "cluster": (
                    cluster_names[cluster]
                    if cluster_names is not None
                    else f"cluster{cluster}"
                ),
                "size": int(len(members)),
                "sample_fraction": round(float(len(members) / len(cluster_ids)), 6),
                "mean_raw_spectrum": sampled_mean,
            }
        )
    return prototypes, [f"uniform_raw_mean_spectrum_{len(band_indices)}_bands"]


def prepare_cluster_evidence(
    discovery_global: np.ndarray,
    all_x: np.ndarray,
    cache: Dict[str, np.ndarray],
    raw: np.ndarray,
    split: PairSplit,
    cluster_ids: np.ndarray,
    centers: np.ndarray,
    membership_confidence: np.ndarray,
    representative_space_x: np.ndarray,
    config: PipelineConfig,
    dataset: DatasetBundle,
    cluster_names: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Select evidence generation while leaving the full card path unchanged."""
    if config.evidence_mode == "structured_card":
        return prepare_cluster_cards(
            discovery_global,
            all_x,
            cache,
            raw,
            split,
            cluster_ids,
            centers,
            membership_confidence,
            representative_space_x,
            config,
            dataset,
            cluster_names,
        )
    if config.evidence_mode == "raw_mean_prototype":
        return prepare_raw_mean_prototypes(
            discovery_global,
            cache,
            raw,
            cluster_ids,
            config,
            dataset,
            cluster_names,
        )
    raise ValueError(f"Unknown evidence_mode: {config.evidence_mode}")


def fit_secondary_partition(
    discovery_x: np.ndarray,
    primary_cluster_ids: np.ndarray,
    subclusters_per_primary: int,
    pca_dim: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[int]]:
    """Reuse the primary clustering module to split every parent locally."""
    leaf_ids = np.full(len(discovery_x), -1, dtype=np.int64)
    confidence = np.zeros(len(discovery_x), dtype=np.float32)
    centers, names, parent_by_leaf = [], [], []
    next_leaf = 0
    for primary in np.unique(primary_cluster_ids):
        members = np.where(primary_cluster_ids == primary)[0]
        child_count = min(subclusters_per_primary, len(members))
        local_ids, _, local_confidence, _ = fit_clusters(
            discovery_x[members],
            microcluster_count=child_count,
            pca_dim=pca_dim,
            seed=seed + int(primary) + 1,
        )
        for child in range(child_count):
            child_members = members[local_ids == child]
            leaf_ids[child_members] = next_leaf
            confidence[child_members] = local_confidence[local_ids == child]
            centers.append(discovery_x[child_members].mean(axis=0))
            names.append(f"cluster{int(primary)}.sub{child}")
            parent_by_leaf.append(int(primary))
            next_leaf += 1
    return (
        leaf_ids,
        np.stack(centers).astype(np.float32),
        confidence,
        names,
        parent_by_leaf,
    )


def reconcile_primary_and_secondary(
    discovery_x: np.ndarray,
    primary_cluster_ids: np.ndarray,
    primary_assignments: Sequence[Dict[str, Any]],
    secondary_cluster_ids: np.ndarray,
    secondary_assignments: Sequence[Dict[str, Any]],
    parent_by_secondary: Sequence[int],
    missing_primary_classes: Sequence[str],
    name_to_internal: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Keep primary labels unless local child disagreement supports a missing class."""
    decisions = []
    mixed_parents = set()
    for primary in sorted(set(parent_by_secondary)):
        child_indices = [i for i, parent in enumerate(parent_by_secondary) if parent == primary]
        child_seed_labels = {
            secondary_assignments[i]["seed_class"]
            for i in child_indices
            if secondary_assignments[i].get("seed_class") is not None
        }
        reliable_labels = {
            secondary_assignments[i]["seed_class"]
            for i in child_indices
            if secondary_assignments[i].get("reliable_for_initialization", False)
        }
        forced_labels = {
            secondary_assignments[i]["seed_class"]
            for i in child_indices
            if secondary_assignments[i].get("forced_low_confidence", False)
        }
        supported_labels = set(child_seed_labels)
        primary_seed_class = primary_assignments[primary].get("seed_class")
        if primary_seed_class is not None:
            supported_labels.add(primary_seed_class)
        missing_found = sorted(
            child_seed_labels.intersection(missing_primary_classes)
        )
        forced_missing_found = bool(
            forced_labels.intersection(missing_primary_classes)
        )
        mixed_confirmed = bool(
            missing_found
            and (len(supported_labels) >= 2 or forced_missing_found)
        )
        if mixed_confirmed:
            mixed_parents.add(primary)
        decisions.append(
            {
                "parent_cluster": f"cluster{primary}",
                "primary_class": primary_assignments[primary]["predicted_class"],
                "reliable_child_classes": sorted(reliable_labels),
                "forced_child_classes": sorted(forced_labels),
                "missing_classes_found": missing_found,
                "mixed_parent_confirmed": mixed_confirmed,
                "decision": (
                    "accept_reliable_children"
                    if mixed_confirmed
                    else "preserve_primary_label"
                ),
            }
        )

    final_cluster_ids = np.full(len(discovery_x), -1, dtype=np.int64)
    final_assignments, final_centers = [], []
    next_cluster = 0
    for primary, primary_assignment in enumerate(primary_assignments):
        primary_members = np.where(primary_cluster_ids == primary)[0]
        if primary not in mixed_parents:
            final_cluster_ids[primary_members] = next_cluster
            inherited = dict(primary_assignment)
            inherited["cluster"] = f"cluster{primary}"
            inherited["assignment_source"] = "primary_preserved"
            final_assignments.append(inherited)
            final_centers.append(discovery_x[primary_members].mean(axis=0))
            next_cluster += 1
            continue

        child_indices = [i for i, parent in enumerate(parent_by_secondary) if parent == primary]
        primary_seed_class = primary_assignment.get("seed_class")
        child_has_primary_seed = any(
            secondary_assignments[index].get("seed_class") == primary_seed_class
            for index in child_indices
        )
        inherit_primary_child = None
        if primary_seed_class is not None and not child_has_primary_seed:
            eligible_children = [
                index
                for index in child_indices
                if not secondary_assignments[index].get(
                    "forced_low_confidence", False
                )
            ]
            if eligible_children:
                inherit_primary_child = max(
                    eligible_children,
                    key=lambda index: float(
                        secondary_assignments[index]
                        .get("class_scores", {})
                        .get(primary_seed_class, 0.0)
                    ),
                )
        for child_index in child_indices:
            child_members = np.where(secondary_cluster_ids == child_index)[0]
            resolved = dict(secondary_assignments[child_index])
            if child_index == inherit_primary_child:
                resolved["seed_class"] = primary_seed_class
                resolved["seed_label"] = name_to_internal[primary_seed_class]
                resolved["reliable_for_initialization"] = True
                resolved["inherited_from_primary"] = True
                resolved["confidence"] = float(primary_assignment["confidence"])
            resolved["assignment_source"] = (
                "secondary_forced_low_confidence_child"
                if resolved.get("forced_low_confidence", False)
                else (
                    "secondary_child_inherits_primary_anchor"
                    if resolved.get("inherited_from_primary", False)
                    else (
                    "secondary_mixed_child"
                    if resolved["reliable_for_initialization"]
                    else "secondary_ambiguous_child_unbound"
                    )
                )
            )
            final_cluster_ids[child_members] = next_cluster
            final_assignments.append(resolved)
            final_centers.append(discovery_x[child_members].mean(axis=0))
            next_cluster += 1

    return (
        final_cluster_ids,
        np.stack(final_centers).astype(np.float32),
        final_assignments,
        decisions,
    )


def load_class_prompts(path: str, candidate_names: Sequence[str]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as stream:
        prompts = json.load(stream)
    missing = [name for name in candidate_names if name not in prompts]
    if missing:
        raise KeyError(f"Missing class prompts: {missing}")
    prior_fields = (
        "Original_description",
        "Spectral_prior",
        "Latent_structure_prior",
    )
    output = {}
    for name in candidate_names:
        entry = prompts[name]
        if not isinstance(entry, dict):
            raise TypeError(f"Prompt entry for {name} must be an object.")
        missing_fields = [
            field for field in prior_fields if not str(entry.get(field, "")).strip()
        ]
        if missing_fields:
            raise KeyError(f"Missing prompt fields for {name}: {missing_fields}")
        output[name] = {field: entry[field] for field in prior_fields}
    return output


def build_prompt(
    candidate_names: Sequence[str],
    class_prompts: Dict[str, Any],
    cards: Sequence[Dict[str, Any]],
    stage: str = "primary",
    missing_reliable_classes: Optional[Sequence[str]] = None,
    parent_context: Optional[Sequence[Dict[str, Any]]] = None,
    candidate_prompt_rules: Optional[Dict[str, str]] = None,
) -> str:
    feature_names = [
        key
        for key in cards[0]["spectral_evidence"]
        if key in SPECTRAL_FEATURE_DEFINITIONS
    ]
    feature_definitions = {
        key: SPECTRAL_FEATURE_DEFINITIONS[key] for key in feature_names
    }
    schema = {
        "cluster_assignments": {
            card["cluster"]: {
                "predicted_class": "one candidate class",
                "class_scores": {name: 0.0 for name in candidate_names},
                "evidence_votes": {
                    "spectral": "one candidate class",
                    "latent_relation": "one candidate class",
                    "spatial_structure": "one candidate class",
                },
                "ambiguous": False,
                "reason": "short comparative reason using multiple independent clues",
            }
            for card in cards
        },
        "merged_classes": {
            name: ["zero or more high-confidence cluster ids"]
            for name in candidate_names
        },
        "ambiguous_clusters": ["zero or more cluster ids"],
        "missing_candidate_classes": [],
        "global_reasoning": "short global consistency check",
    }
    lines = [
        "You are an expert in hyperspectral remote sensing, latent representation "
        "analysis, and spatial morphology.",
        f"This is the {stage} cluster-identification stage. Infer the unseen class "
        "of each unlabeled hyperspectral cluster using "
        "your domain knowledge and the extracted evidence below.",
        "Candidate classes: " + ", ".join(candidate_names) + ".",
        "The full unlabeled sample set contains all candidate classes, but a GMM "
        "partition is not guaranteed to isolate every class as a distinct cluster.",
        "Do not force every candidate class to appear in the cluster names. It is "
        "valid for the reliable decisions at this stage to cover only one or two "
        "classes when another class is mixed inside larger clusters.",
        "Several clusters may belong to the same class. Name every cluster, then "
        "merge high-confidence clusters assigned to the same class.",
        "Evidence importance depends on class discrimination. Use the most "
        "discriminative evidence for each candidate class pair.",
        "Feature definitions marked original-scale preserve response magnitude. "
        "Definitions marked raw-derived describe ratios or contrasts computed from "
        "original-scale responses. Definitions marked within-spectrum scaled describe "
        "relative shape after independently scaling each spectrum and do not represent "
        "absolute reflectance.",
        "Interpret original-scale evidence first. Use raw-derived and within-spectrum "
        "scaled evidence as complementary information; within-spectrum scaled evidence "
        "must not override a consistent conclusion supported by original-scale evidence.",
        "A class decision must be supported by multiple independent clues.",
        "Judge spectral evidence, latent relations, and spatial structure jointly and "
        "comparatively. Their weights are not fixed.",
        "Use only the supplied extracted evidence; do not assume that one absolute "
        "feature or one spatial pattern is universally decisive.",
        "Representative variability and GMM assignment confidence describe evidence "
        "reliability only; they are not semantic class purity.",
        "If evidence sources conflict, set ambiguous=true rather than inventing confidence.",
        "Selected spectral feature definitions:",
        json.dumps(feature_definitions, ensure_ascii=False, separators=(",", ":")),
        "",
        "Use the researcher-supplied candidate priors as active semantic guidance "
        "when interpreting the numerical evidence, not as background text.",
        "Candidate prior knowledge supplied by the researcher:",
        json.dumps(class_prompts, ensure_ascii=False, separators=(",", ":")),
        "",
        "Cluster evidence cards. Every card uses the same three-part template:",
    ]
    for name in candidate_names:
        rule = (candidate_prompt_rules or {}).get(name)
        if rule:
            lines.insert(3, rule)
    if missing_reliable_classes:
        lines.extend(
            [
                "Primary-stage reliable anchors were absent for: "
                + ", ".join(missing_reliable_classes)
                + ".",
                "These child clusters were created to search for evidence that the "
                "primary partition may have hidden. Examine them carefully, but do "
                "not assign a missing class merely to satisfy class coverage.",
            ]
        )
    if parent_context:
        lines.extend(
            [
                "Only children of high-heterogeneity primary clusters are shown. "
                "The primary decisions below are prior evidence, not labels that "
                "must be copied or contradicted.",
                "A missing class should be proposed only when one child differs "
                "reliably from siblings in the same parent. A unanimous whole-parent "
                "label flip is a parent/child semantic conflict, not evidence of a "
                "new mixed subpopulation.",
                "Primary parent context:",
                json.dumps(
                    list(parent_context),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            ]
        )
    lines.extend(
        json.dumps(card, ensure_ascii=False, separators=(",", ":"))
        for card in cards
    )
    lines.extend(
        [
            "",
            "Return only valid JSON. For every microcluster, predicted_class must be "
            "the highest-scoring candidate, class_scores must sum to 1, and at least "
            "two evidence_votes must support a non-ambiguous decision.",
            "Report missing_candidate_classes honestly when no cluster provides "
            "reliable independent evidence for a candidate. Never fabricate class "
            "coverage.",
            json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
        ]
    )
    return "\n".join(lines)


def build_raw_mean_prototype_prompt(
    candidate_names: Sequence[str],
    class_prompts: Dict[str, Any],
    prototypes: Sequence[Dict[str, Any]],
    stage: str = "primary",
    missing_reliable_classes: Optional[Sequence[str]] = None,
    parent_context: Optional[Sequence[Dict[str, Any]]] = None,
    candidate_prompt_rules: Optional[Dict[str, str]] = None,
) -> str:
    """Prompt for removing the complete structured evidence-card module."""
    schema = {
        "cluster_assignments": {
            prototype["cluster"]: {
                "predicted_class": "one candidate class",
                "class_scores": {name: 0.0 for name in candidate_names},
                "evidence_votes": {
                    "raw_spectral_prototype": "one candidate class"
                },
                "ambiguous": False,
                "reason": "short reason based only on the raw mean spectrum",
            }
            for prototype in prototypes
        },
        "merged_classes": {
            name: ["zero or more high-confidence cluster ids"]
            for name in candidate_names
        },
        "ambiguous_clusters": ["zero or more cluster ids"],
        "missing_candidate_classes": [],
        "global_reasoning": "short global consistency check",
    }
    lines = [
        "You are an expert in hyperspectral remote sensing.",
        f"This is the {stage} cluster-identification stage.",
        "Candidate classes: " + ", ".join(candidate_names) + ".",
        "The structured spectral-latent-spatial evidence-card construction module "
        "has been removed for this ablation.",
        "For each cluster, you receive only its size and one uniformly sampled "
        "original-scale mean spectrum. No representative spectrum, variability, "
        "engineered spectral indicator, latent relation, spatial morphology, "
        "relative rank, or evidence reliability is available.",
        "Several clusters may belong to the same class, and a candidate class may "
        "be mixed inside another cluster. Do not fabricate class coverage.",
        "Use the supplied researcher priors to interpret only the raw mean spectrum.",
        "Candidate prior knowledge supplied by the researcher:",
        json.dumps(class_prompts, ensure_ascii=False, separators=(",", ":")),
        "",
        "Minimal raw cluster prototypes:",
    ]
    for name in candidate_names:
        rule = (candidate_prompt_rules or {}).get(name)
        if rule:
            lines.insert(3, rule)
    if missing_reliable_classes:
        lines.append(
            "Primary-stage reliable anchors were absent for: "
            + ", ".join(missing_reliable_classes)
            + ". Examine child prototypes without forcing coverage."
        )
    if parent_context:
        lines.extend(
            [
                "Primary parent context:",
                json.dumps(
                    list(parent_context),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            ]
        )
    lines.extend(
        json.dumps(prototype, ensure_ascii=False, separators=(",", ":"))
        for prototype in prototypes
    )
    lines.extend(
        [
            "",
            "Return only valid JSON. predicted_class must be the highest-scoring "
            "candidate and class_scores must sum to 1. The single evidence vote "
            "must report the class supported by the raw spectral prototype. Set "
            "ambiguous=true when that prototype is insufficient.",
            json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
        ]
    )
    return "\n".join(lines)


def build_evidence_prompt(
    config: PipelineConfig,
    candidate_names: Sequence[str],
    class_prompts: Dict[str, Any],
    evidence_rows: Sequence[Dict[str, Any]],
    stage: str = "primary",
    missing_reliable_classes: Optional[Sequence[str]] = None,
    parent_context: Optional[Sequence[Dict[str, Any]]] = None,
    candidate_prompt_rules: Optional[Dict[str, str]] = None,
) -> str:
    if config.evidence_mode == "structured_card":
        return build_prompt(
            candidate_names,
            class_prompts,
            evidence_rows,
            stage=stage,
            missing_reliable_classes=missing_reliable_classes,
            parent_context=parent_context,
            candidate_prompt_rules=candidate_prompt_rules,
        )
    if config.evidence_mode == "raw_mean_prototype":
        return build_raw_mean_prototype_prompt(
            candidate_names,
            class_prompts,
            evidence_rows,
            stage=stage,
            missing_reliable_classes=missing_reliable_classes,
            parent_context=parent_context,
            candidate_prompt_rules=candidate_prompt_rules,
        )
    raise ValueError(f"Unknown evidence_mode: {config.evidence_mode}")


def call_llm(prompt: str, config: PipelineConfig) -> Tuple[str, Dict[str, Any]]:
    return call_chat_json(prompt, config)


def parse_response(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def normalize_scores(raw: Any, names: Sequence[str]) -> np.ndarray:
    if not isinstance(raw, dict):
        raw = {}
    values = np.asarray([max(0.0, float(raw.get(name, 0.0))) for name in names])
    if values.sum() == 0:
        values[:] = 1.0
    return values / values.sum()


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def assign_cluster_names(
    parsed: Dict[str, Any],
    cards: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
    config: PipelineConfig,
    name_to_internal: Dict[str, int],
    evidence_names: Sequence[str] = STRUCTURED_EVIDENCE_NAMES,
) -> List[Dict[str, Any]]:
    raw_assignments = parsed.get("cluster_assignments", {})
    output = []
    for card in cards:
        if card["cluster"] not in raw_assignments:
            raise ValueError(f"LLM response is missing {card['cluster']}.")
        row = raw_assignments[card["cluster"]]
        scores = normalize_scores(row.get("class_scores"), candidate_names)
        order = np.argsort(scores)[::-1]
        label_index = int(order[0])
        second_index = int(order[1]) if len(order) > 1 else label_index
        class_name = candidate_names[label_index]
        confidence = float(scores[label_index])
        margin = float(scores[label_index] - scores[second_index])
        llm_ambiguous = parse_bool(row.get("ambiguous", False))
        raw_votes = row.get("evidence_votes", {})
        evidence_votes = {
            evidence: (
                str(raw_votes.get(evidence, "")).strip()
                if str(raw_votes.get(evidence, "")).strip() in candidate_names
                else "unresolved"
            )
            for evidence in evidence_names
        }
        supporting_evidence_count = sum(
            vote == class_name for vote in evidence_votes.values()
        )
        minimum_supporting_evidence = (
            1
            if tuple(evidence_names) == RAW_MEAN_PROTOTYPE_EVIDENCE_NAMES
            else 2
        )
        reliable = bool(
            not llm_ambiguous
            and confidence >= config.llm_min_score
            and margin >= config.llm_min_margin
            and supporting_evidence_count >= minimum_supporting_evidence
        )
        output.append(
            {
                "cluster": card["cluster"],
                "predicted_class": class_name,
                "predicted_label": name_to_internal[class_name],
                "confidence": confidence,
                "margin": margin,
                "llm_ambiguous": llm_ambiguous,
                "evidence_votes": evidence_votes,
                "supporting_evidence_count": supporting_evidence_count,
                "reliable_for_initialization": reliable,
                "seed_class": class_name if reliable else None,
                "seed_label": name_to_internal[class_name] if reliable else None,
                "class_scores": {
                    name: float(scores[index])
                    for index, name in enumerate(candidate_names)
                },
                "reason": str(row.get("reason", "")),
            }
        )
    return output


def assignment_coverage(
    assignments: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
    parsed_response: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    predicted = {row["predicted_class"] for row in assignments}
    reliable = {
        row["predicted_class"]
        for row in assignments
        if row["reliable_for_initialization"]
    }
    reported_missing = {
        str(name)
        for name in (
            (parsed_response or {}).get("missing_candidate_classes", [])
        )
        if str(name) in candidate_names
    }
    return {
        "missing_predictions": [
            name for name in candidate_names if name not in predicted
        ],
        "missing_reliable_evidence": [
            name
            for name in candidate_names
            if name not in reliable or name in reported_missing
        ],
        "llm_reported_missing": [
            name for name in candidate_names if name in reported_missing
        ],
    }


def missing_seed_classes(
    assignments: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
) -> List[str]:
    seeded = {
        str(row["seed_class"])
        for row in assignments
        if row.get("seed_class") in candidate_names
    }
    return [name for name in candidate_names if name not in seeded]


def force_low_confidence_secondary_anchors(
    assignments: Sequence[Dict[str, Any]],
    missing_classes: Sequence[str],
    name_to_internal: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Give each still-missing class one reversible, low-weight child seed."""
    output = [dict(row) for row in assignments]
    used = set()
    seed_counts: Dict[str, int] = {}
    for row in output:
        seed_class = row.get("seed_class")
        if seed_class is not None:
            seed_counts[str(seed_class)] = seed_counts.get(str(seed_class), 0) + 1
    forced_rows = []
    for class_name in missing_classes:
        ranked = []
        for index, row in enumerate(output):
            score = float(row.get("class_scores", {}).get(class_name, 0.0))
            current_seed_class = row.get("seed_class")
            protects_only_seed = bool(
                current_seed_class is not None
                and seed_counts.get(str(current_seed_class), 0) <= 1
            )
            ranked.append(
                (
                    1.0 if index not in used else 0.0,
                    0.0 if protects_only_seed else 1.0,
                    score,
                    1.0 if row.get("seed_label") is None else 0.0,
                    1.0 if row.get("llm_ambiguous", False) else 0.0,
                    -float(row.get("confidence", 0.0)),
                    -index,
                )
            )
        chosen = int(max(range(len(output)), key=lambda index: ranked[index]))
        row = output[chosen]
        original_class = row["predicted_class"]
        previous_seed_class = row.get("seed_class")
        row["forced_low_confidence"] = True
        row["forced_from_predicted_class"] = original_class
        row["forced_class_score"] = float(
            row.get("class_scores", {}).get(class_name, 0.0)
        )
        row["seed_class"] = class_name
        row["seed_label"] = name_to_internal[class_name]
        row["seed_status"] = "FORCED_LOW_CONFIDENCE"
        row["reliable_for_initialization"] = False
        if previous_seed_class is not None:
            seed_counts[str(previous_seed_class)] = max(
                0,
                seed_counts.get(str(previous_seed_class), 0) - 1,
            )
        seed_counts[class_name] = seed_counts.get(class_name, 0) + 1
        used.add(chosen)
        forced_rows.append(
            {
                "cluster": row["cluster"],
                "forced_seed_class": class_name,
                "llm_predicted_class": original_class,
                "llm_class_score": row["forced_class_score"],
            }
        )
    return output, forced_rows


def merge_cluster_assignments(
    assignments: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
) -> Dict[str, Any]:
    return {
        "merged_classes": {
            name: [
                row["cluster"]
                for row in assignments
                if row["predicted_class"] == name
                and row["reliable_for_initialization"]
            ]
            for name in candidate_names
        },
        "ambiguous_clusters": [
            row["cluster"]
            for row in assignments
            if not row["reliable_for_initialization"]
        ],
        "forced_low_confidence_clusters": [
            row["cluster"]
            for row in assignments
            if row.get("forced_low_confidence", False)
        ],
    }


def identify_clusters_with_retries(
    prompt: str,
    cards: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
    config: PipelineConfig,
    name_to_internal: Dict[str, int],
    evidence_names: Sequence[str] = STRUCTURED_EVIDENCE_NAMES,
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    attempts = []
    current_prompt = prompt
    for attempt_index in range(1, config.llm_max_attempts + 1):
        try:
            raw_response, call_metadata = call_llm(current_prompt, config)
            parsed = parse_response(raw_response)
            assignments = assign_cluster_names(
                parsed,
                cards,
                candidate_names,
                config,
                name_to_internal,
                evidence_names,
            )
            coverage = assignment_coverage(
                assignments,
                candidate_names,
                parsed,
            )
            attempts.append(
                {
                    "attempt": attempt_index,
                    "prompt": current_prompt,
                    "raw_response": raw_response,
                    "call_metadata": call_metadata,
                    "coverage": coverage,
                }
            )
            return raw_response, parsed, assignments, attempts
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            attempts.append(
                {
                    "attempt": attempt_index,
                    "prompt": current_prompt,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            current_prompt = (
                prompt
                + "\nYour previous response could not be parsed because: "
                + str(exc)
                + "\nReturn one complete valid JSON object matching the schema exactly. "
                "Do not change decisions merely to make every candidate class appear."
            )
    raise RuntimeError(
        "LLM failed to return a complete valid cluster assignment after "
        f"{config.llm_max_attempts} attempts."
    )


def _semantic_document(value: Any) -> str:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True)
        .replace("_", " ")
        .replace("-", " ")
    )


def _evidence_sections(
    row: Dict[str, Any],
    evidence_names: Sequence[str],
) -> Dict[str, Any]:
    if tuple(evidence_names) == STRUCTURED_EVIDENCE_NAMES:
        return {
            "spectral": row.get("spectral_evidence", {}),
            "latent_relation": row.get("latent_relation", {}),
            "spatial_structure": row.get("spatial_structure", {}),
        }
    if tuple(evidence_names) == RAW_MEAN_PROTOTYPE_EVIDENCE_NAMES:
        return {
            "raw_spectral_prototype": row.get("mean_raw_spectrum", []),
        }
    return {
        "mean_spectrum": row.get("mean_raw_spectrum", []),
        "representative_spectra": row.get(
            "representative_median_raw_spectrum", []
        ),
        "within_cluster_variability": row.get("within_cluster_raw_std", []),
    }


def identify_clusters_by_tfidf_similarity(
    cards: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
    class_prompts: Dict[str, Any],
    config: PipelineConfig,
    name_to_internal: Dict[str, int],
    candidate_prompt_rules: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic non-LLM semantic baseline for the LLM ablation."""
    evidence_names = evidence_names_for_mode(config.evidence_mode)
    prior_documents = []
    for name in candidate_names:
        prior = class_prompts[name]
        rule = (candidate_prompt_rules or {}).get(name, "")
        prior_documents.append(
            _semantic_document(
                {
                    "class": name,
                    "prior": prior,
                    "candidate_rule": rule,
                }
            )
        )

    section_documents = []
    section_lookup = []
    for card_index, card in enumerate(cards):
        for evidence_name, section in _evidence_sections(
            card, evidence_names
        ).items():
            section_lookup.append((card_index, evidence_name))
            section_documents.append(_semantic_document(section))

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    matrix = vectorizer.fit_transform(prior_documents + section_documents)
    prior_matrix = matrix[: len(candidate_names)]
    section_matrix = matrix[len(candidate_names) :]
    similarities = cosine_similarity(section_matrix, prior_matrix)

    per_card_scores = [
        np.zeros((len(evidence_names), len(candidate_names)), dtype=np.float64)
        for _ in cards
    ]
    evidence_index = {name: index for index, name in enumerate(evidence_names)}
    for row_index, (card_index, evidence_name) in enumerate(section_lookup):
        per_card_scores[card_index][evidence_index[evidence_name]] = similarities[
            row_index
        ]

    parsed_assignments: Dict[str, Any] = {}
    similarity_rows = []
    temperature = config.semantic_similarity_temperature
    for card, channel_scores in zip(cards, per_card_scores):
        aggregate = channel_scores.mean(axis=0)
        logits = aggregate / temperature
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        votes = {
            evidence_name: candidate_names[int(np.argmax(channel_scores[index]))]
            for index, evidence_name in enumerate(evidence_names)
        }
        predicted_index = int(np.argmax(probabilities))
        parsed_assignments[card["cluster"]] = {
            "predicted_class": candidate_names[predicted_index],
            "class_scores": {
                name: float(probabilities[index])
                for index, name in enumerate(candidate_names)
            },
            "evidence_votes": votes,
            "ambiguous": False,
            "reason": (
                "Deterministic TF-IDF semantic similarity; no generative LLM "
                "reasoning was used."
            ),
        }
        similarity_rows.append(
            {
                "cluster": card["cluster"],
                "evidence_channel_scores": {
                    evidence_name: {
                        name: float(channel_scores[evidence_index[evidence_name], index])
                        for index, name in enumerate(candidate_names)
                    }
                    for evidence_name in evidence_names
                },
                "aggregate_scores": {
                    name: float(aggregate[index])
                    for index, name in enumerate(candidate_names)
                },
            }
        )
    parsed = {
        "cluster_assignments": parsed_assignments,
        "missing_candidate_classes": [],
        "global_reasoning": (
            "Frozen deterministic TF-IDF word/character similarity baseline."
        ),
        "semantic_similarity_diagnostics": similarity_rows,
    }
    raw_response = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    assignments = assign_cluster_names(
        parsed,
        cards,
        candidate_names,
        config,
        name_to_internal,
        evidence_names,
    )
    attempts = [
        {
            "attempt": 1,
            "aligner": "tfidf_similarity",
            "raw_response": raw_response,
            "coverage": assignment_coverage(
                assignments,
                candidate_names,
                parsed,
            ),
        }
    ]
    return raw_response, parsed, assignments, attempts


def identify_clusters(
    prompt: str,
    cards: Sequence[Dict[str, Any]],
    candidate_names: Sequence[str],
    class_prompts: Dict[str, Any],
    config: PipelineConfig,
    name_to_internal: Dict[str, int],
    candidate_prompt_rules: Optional[Dict[str, str]] = None,
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select semantic alignment while preserving DeepSeek as the default path."""
    evidence_names = evidence_names_for_mode(config.evidence_mode)
    if config.semantic_aligner in {"deepseek", "llm"}:
        return identify_clusters_with_retries(
            prompt,
            cards,
            candidate_names,
            config,
            name_to_internal,
            evidence_names,
        )
    return identify_clusters_by_tfidf_similarity(
        cards,
        candidate_names,
        class_prompts,
        config,
        name_to_internal,
        candidate_prompt_rules,
    )


def compare_with_hidden_truth(
    assignments: Sequence[Dict[str, Any]],
    cluster_ids: np.ndarray,
    hidden_labels: np.ndarray,
    internal_to_name: Dict[int, str],
) -> Dict[str, Any]:
    rows = []
    correct_samples = 0
    for cluster, assignment in enumerate(assignments):
        members = np.where(cluster_ids == cluster)[0]
        labels, counts = np.unique(hidden_labels[members], return_counts=True)
        majority = int(labels[np.argmax(counts)])
        correct = int(assignment["predicted_label"]) == majority
        correct_samples += int(
            np.sum(hidden_labels[members] == int(assignment["predicted_label"]))
        )
        rows.append(
            {
                "cluster": assignment["cluster"],
                "predicted_class": assignment["predicted_class"],
                "hidden_true_class": internal_to_name[majority],
                "correct": bool(correct),
                "confidence": assignment["confidence"],
                "margin": assignment["margin"],
                "ambiguous": assignment["llm_ambiguous"],
                "reliable_for_initialization": assignment[
                    "reliable_for_initialization"
                ],
                "supporting_evidence_count": assignment[
                    "supporting_evidence_count"
                ],
                "evidence_votes": assignment["evidence_votes"],
                "seed_class": assignment["seed_class"],
                "forced_low_confidence": bool(
                    assignment.get("forced_low_confidence", False)
                ),
                "size": int(len(members)),
                "purity": float(counts.max() / counts.sum()),
                "composition": {
                    internal_to_name[int(label)]: int(count)
                    for label, count in zip(labels, counts)
                },
            }
        )
    return {
        "rows": rows,
        "cluster_accuracy": float(np.mean([row["correct"] for row in rows])),
        "sample_level_pseudo_label_accuracy": float(
            correct_samples / len(hidden_labels)
        ),
    }


def print_cluster_result(candidate_names: Sequence[str], comparison: Dict[str, Any]) -> None:
    print("\n[cluster identification]")
    print("Original unseen classes: " + " + ".join(candidate_names))
    print(
        f"{'cluster':<10} {'predicted':<24} {'hidden truth':<24} "
        f"{'LLM confidence':<16} seed status"
    )
    for row in comparison["rows"]:
        result = "CORRECT" if row["correct"] else "WRONG"
        if row["forced_low_confidence"]:
            seed_status = f"FORCED->{row['seed_class']}"
        elif row["reliable_for_initialization"]:
            seed_status = "RELIABLE"
        else:
            seed_status = "AMBIGUOUS"
        print(
            f"{row['cluster']:<10} {row['predicted_class']:<24} "
            f"{row['hidden_true_class']:<24} "
            f"{row['confidence']:.3f}/{row['margin']:.3f}     "
            f"{seed_status} | {result}"
        )
    print(
        f"microcluster-majority accuracy={comparison['cluster_accuracy']:.4f} | "
        "sample-level pseudo-label accuracy="
        f"{comparison['sample_level_pseudo_label_accuracy']:.4f}"
    )


def plot_clusters(
    path: str,
    x: np.ndarray,
    cluster_ids: np.ndarray,
    hidden_labels: np.ndarray,
    assignments: Optional[Sequence[Dict[str, Any]]],
    seed: int,
    internal_to_name: Dict[int, str],
) -> None:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(x))
    if len(indices) > 12000:
        indices = np.sort(rng.choice(indices, 12000, replace=False))
    points = PCA(n_components=2, random_state=seed).fit_transform(x[indices])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=170)
    assignment_map = {
        index: (row["cluster"], row["predicted_class"])
        for index, row in enumerate(assignments or [])
    }
    for cluster in np.unique(cluster_ids):
        mask = cluster_ids[indices] == cluster
        label = f"cluster{cluster}"
        if cluster in assignment_map:
            cluster_name, predicted_class = assignment_map[cluster]
            label = f"{cluster_name} -> {predicted_class}"
        axes[0].scatter(points[mask, 0], points[mask, 1], s=7, alpha=0.5, label=label)
    for label in np.unique(hidden_labels):
        mask = hidden_labels[indices] == label
        axes[1].scatter(
            points[mask, 0],
            points[mask, 1],
            s=7,
            alpha=0.5,
            label=internal_to_name[int(label)],
        )
    axes[0].set_title("GMM clusters and LLM names")
    axes[1].set_title("Hidden truth (diagnostic only)")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
