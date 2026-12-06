# -*- coding: utf-8 -*-
"""Configuration and shared constants for the iterative unseen pipeline."""

from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
LONGKOU_ROOT = WORKSPACE_ROOT
CONFIG_DIR = os.path.join(WORKSPACE_ROOT, "configs")
CACHE_SCHEMA_VERSION = 1
DEEPSEEK_API_KEY = ""  # Credentials must never be embedded in source.
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"

@dataclass(frozen=True)
class EncoderConfig:
    type: str
    physical_bands: int
    append_xy_channels: bool
    patch_size: int
    latent_dim: int
    input_channels: int

    @property
    def model_bands(self) -> int:
        return self.physical_bands + (2 if self.append_xy_channels else 0)


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    data_path: str
    gt_path: str
    data_key: Optional[str]
    gt_key: Optional[str]
    label_ids: Tuple[int, ...]
    class_names: Dict[int, str]
    ignored_labels: Tuple[int, ...]
    wavelength_start_nm: float
    wavelength_end_nm: float
    wavelength_count: int
    normalization: str
    encoder: EncoderConfig
    prompt_path: str
    candidate_prompt_rules: Dict[str, str]


@dataclass
class ExperimentConfig:
    # Ablation switches. Their defaults are the unchanged full method.
    representation_mode: str = "vae"
    # Optional PCA-only ablation dimensionality; None keeps the legacy rule.
    pca_component_count: Optional[int] = None
    # PCA input geometry.  "spectrum" is the established center-pixel path;
    # "patch" is an isolated spectral-spatial sensitivity experiment.
    pca_input_mode: str = "spectrum"
    evidence_mode: str = "structured_card"
    semantic_aligner: str = "deepseek"
    raw_mean_band_count: int = 16
    semantic_similarity_temperature: float = 0.10
    data_protocol: str = "global_stratified_holdout"
    unseen_label_ids: Tuple[int, ...] = (3, 4, 6)
    seed: int = 42
    test_ratio: float = 0.20
    seen_val_ratio: float = 0.10
    global_test_ratio: float = 0.20
    vae_val_ratio: float = 0.10
    representative_count: int = 20
    microcluster_count: int = 6
    secondary_subclusters_per_primary: int = 3
    cluster_pca_dim: int = 32
    # The legacy experiments keep provider="deepseek" and therefore retain
    # their exact request path.  Other OpenAI-compatible providers can be
    # selected without changing evidence cards, prompts, or downstream logic.
    llm_provider: str = "deepseek"
    llm_model: str = ""
    llm_api_url: str = ""
    llm_api_key_env: str = ""
    llm_secrets_path: Optional[str] = None
    llm_enable_thinking: bool = False
    llm_temperature: float = 0.0
    llm_timeout: int = 120
    llm_max_attempts: int = 3
    call_llm: bool = True
    # Optional experiment-only replay source. When set, semantic decisions are
    # loaded from a completed run with identical clusters instead of calling
    # the API. The default remains the unchanged live-LLM pipeline.
    decision_replay_root: Optional[str] = None
    classifier_epochs: int = 50
    classifier_batch_size: int = 512
    classifier_lr: float = 1e-3
    max_train_per_class: int = 4000
    llm_min_score: float = 0.55
    llm_min_margin: float = 0.20
    iteration_rounds: int = 5
    # False: train only on the unchanged initial cores, with no expansion/relabeling.
    classifier_enable_expansion: bool = True
    initial_core_fraction: float = 0.20
    initial_min_per_microcluster: int = 80
    forced_core_fraction: float = 0.03
    forced_min_per_microcluster: int = 20
    forced_seed_weight: float = 0.15
    iteration_probability_threshold: float = 0.90
    iteration_margin_threshold: float = 0.30
    iteration_add_fraction: float = 0.20
    extraction_batch_size: int = 256
    vae_epochs: int = 45
    vae_batch_size: int = 128
    vae_learning_rate: float = 5e-4
    vae_weight_decay: float = 1e-4
    vae_grad_clip_norm: float = 1.0
    vae_num_workers: int = 0
    vae_recon_loss_weight: float = 1.0
    vae_spectral_loss_weight: float = 0.1
    vae_variance_loss_weight: float = 0.05
    vae_proto_margin_loss_weight: float = 0.0
    force_latent_cache: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    vae_weight_path: str = os.path.join(WORKSPACE_ROOT, "checkpoints", "LongKou_seed42", "vae_best_state.pth")
    prompt_json_path: Optional[str] = None
    latent_cache_path: str = os.path.join(
        WORKSPACE_ROOT,
        "cache",
        "LongKou_seed42",
        "all_latents_global80.npz",
    )
    split_cache_dir: str = os.path.join(WORKSPACE_ROOT, "cache", "LongKou_seed42", "group_views")
    global_split_cache_path: str = os.path.join(
        WORKSPACE_ROOT,
        "cache",
        "LongKou_seed42",
        "global_split.npz",
    )
    vae_split_cache_path: str = os.path.join(
        WORKSPACE_ROOT,
        "cache",
        "LongKou_seed42",
        "vae_split.npz",
    )
    output_root: str = os.path.join(WORKSPACE_ROOT, "outputs", "LongKou_seed42")


# Compatibility name retained so existing commands and imports keep working.
PipelineConfig = ExperimentConfig


def _resolve_workspace_path(value: str) -> str:
    return value if os.path.isabs(value) else os.path.abspath(os.path.join(WORKSPACE_ROOT, value))


def load_dataset_config(path: str) -> DatasetConfig:
    with open(path, "r", encoding="utf-8") as stream:
        raw = json.load(stream)
    wavelength = raw["wavelengths"]
    encoder = EncoderConfig(**raw["encoder"])
    return DatasetConfig(
        name=str(raw["name"]),
        data_path=_resolve_workspace_path(str(raw["data_path"])),
        gt_path=_resolve_workspace_path(str(raw["gt_path"])),
        data_key=raw.get("data_key"),
        gt_key=raw.get("gt_key"),
        label_ids=tuple(int(value) for value in raw["label_ids"]),
        class_names={int(key): str(value) for key, value in raw["class_names"].items()},
        ignored_labels=tuple(int(value) for value in raw.get("ignored_labels", [0])),
        wavelength_start_nm=float(wavelength["start_nm"]),
        wavelength_end_nm=float(wavelength["end_nm"]),
        wavelength_count=int(wavelength["count"]),
        normalization=str(raw["normalization"]),
        encoder=encoder,
        prompt_path=_resolve_workspace_path(str(raw["prompt_path"])),
        candidate_prompt_rules={
            str(key): str(value)
            for key, value in raw.get("candidate_prompt_rules", {}).items()
        },
    )


def load_experiment_config(path: str) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as stream:
        raw = json.load(stream)
    for key in [
        "vae_weight_path",
        "latent_cache_path",
        "split_cache_dir",
        "global_split_cache_path",
        "vae_split_cache_path",
        "output_root",
        "decision_replay_root",
        "llm_secrets_path",
    ]:
        if key in raw and raw[key] is not None:
            raw[key] = _resolve_workspace_path(str(raw[key]))
    if "unseen_label_ids" in raw:
        raw["unseen_label_ids"] = tuple(int(value) for value in raw["unseen_label_ids"])
    config = ExperimentConfig(**raw)
    if config.representation_mode not in {"vae", "pca"}:
        raise ValueError(
            f"Unknown representation_mode: {config.representation_mode}"
        )
    if config.pca_component_count is not None and config.pca_component_count < 1:
        raise ValueError("pca_component_count must be positive.")
    if config.pca_input_mode not in {"spectrum", "patch"}:
        raise ValueError(f"Unknown pca_input_mode: {config.pca_input_mode}")
    if config.evidence_mode not in {
        "structured_card",
        "raw_mean_prototype",
    }:
        raise ValueError(f"Unknown evidence_mode: {config.evidence_mode}")
    if config.semantic_aligner not in {"deepseek", "llm", "tfidf_similarity"}:
        raise ValueError(f"Unknown semantic_aligner: {config.semantic_aligner}")
    if config.llm_provider not in {"deepseek", "dashscope"}:
        raise ValueError(f"Unknown llm_provider: {config.llm_provider}")
    if config.raw_mean_band_count < 3:
        raise ValueError("raw_mean_band_count must be at least 3.")
    if config.semantic_similarity_temperature <= 0:
        raise ValueError("semantic_similarity_temperature must be positive.")
    if config.data_protocol not in {
        "legacy_per_group",
        "global_stratified_holdout",
    }:
        raise ValueError(f"Unknown data_protocol: {config.data_protocol}")
    if not 0.0 < config.global_test_ratio < 1.0:
        raise ValueError("global_test_ratio must be between 0 and 1.")
    if not 0.0 < config.vae_val_ratio < 1.0:
        raise ValueError("vae_val_ratio must be between 0 and 1.")
    return config

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    return value


def save_json(path: str, value: Any) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(jsonable(value), stream, ensure_ascii=False, indent=2)
