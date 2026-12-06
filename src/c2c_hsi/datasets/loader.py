# -*- coding: utf-8 -*-
"""Dataset-neutral container and behavior-preserving LongKou loader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import scipy.io as sio

from config import DatasetConfig, EncoderConfig


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    cube: np.ndarray
    labels: np.ndarray
    class_names: Tuple[str, ...]
    label_ids: Tuple[int, ...]
    num_classes: int
    wavelengths: np.ndarray
    ignored_labels: Tuple[int, ...]
    statistics: Dict[str, np.ndarray]
    raw_to_internal: Dict[int, int]
    internal_to_raw: Dict[int, int]
    internal_to_name: Dict[int, str]
    name_to_internal: Dict[str, int]
    raw_data_path: str
    gt_path: str
    prompt_path: str
    candidate_prompt_rules: Dict[str, str]
    normalization: str
    encoder: EncoderConfig

    @property
    def physical_bands(self) -> int:
        return self.encoder.physical_bands

    def encode_raw_labels(self, values: np.ndarray) -> np.ndarray:
        encoded = np.full(values.shape, -1, dtype=np.int64)
        for raw_label, internal_label in self.raw_to_internal.items():
            encoded[values == raw_label] = internal_label
        if np.any(encoded < 0):
            unknown = np.unique(values[encoded < 0]).tolist()
            raise ValueError(f"Unknown non-background label ids: {unknown}")
        return encoded


def load_dataset_bundle(config: DatasetConfig) -> DatasetBundle:
    raw, gt, stats = load_scene(config)
    raw_to_internal = {
        raw_label: internal_label
        for internal_label, raw_label in enumerate(config.label_ids)
    }
    internal_to_raw = {
        internal_label: raw_label
        for raw_label, internal_label in raw_to_internal.items()
    }
    internal_to_name = {
        internal_label: config.class_names[raw_label]
        for internal_label, raw_label in internal_to_raw.items()
    }
    name_to_internal = {
        name: internal_label for internal_label, name in internal_to_name.items()
    }
    return DatasetBundle(
        name=config.name,
        cube=raw,
        labels=gt,
        class_names=tuple(
            config.class_names[raw_label] for raw_label in config.label_ids
        ),
        label_ids=config.label_ids,
        num_classes=len(config.label_ids),
        wavelengths=np.linspace(
            config.wavelength_start_nm,
            config.wavelength_end_nm,
            config.wavelength_count,
            dtype=np.float32,
        ),
        ignored_labels=config.ignored_labels,
        statistics=stats,
        raw_to_internal=raw_to_internal,
        internal_to_raw=internal_to_raw,
        internal_to_name=internal_to_name,
        name_to_internal=name_to_internal,
        raw_data_path=config.data_path,
        gt_path=config.gt_path,
        prompt_path=config.prompt_path,
        candidate_prompt_rules=config.candidate_prompt_rules,
        normalization=config.normalization,
        encoder=config.encoder,
    )


def load_muufl_bundle(config: DatasetConfig) -> DatasetBundle:
    """Load the nested MATLAB structure distributed with MUUFL Gulfport."""
    content = sio.loadmat(
        config.data_path,
        squeeze_me=True,
        struct_as_record=False,
    )
    selected = config.data_key or "hsi"
    if selected not in content:
        raise KeyError(f"MUUFL root key {selected!r} is missing from {config.data_path}.")
    root = content[selected]
    raw = np.asarray(root.Data, dtype=np.float32)
    gt = np.asarray(root.sceneLabels.labels, dtype=np.int64)
    wavelengths = np.asarray(root.info.wavelength, dtype=np.float32).reshape(-1)

    if raw.ndim != 3 or gt.shape != raw.shape[:2]:
        raise ValueError(
            f"MUUFL cube/label shapes are incompatible: {raw.shape} and {gt.shape}."
        )
    if raw.shape[-1] != config.encoder.physical_bands:
        raise ValueError(
            f"MUUFL cube has {raw.shape[-1]} bands but encoder config declares "
            f"{config.encoder.physical_bands}."
        )
    if len(wavelengths) != raw.shape[-1]:
        raise ValueError(
            f"MUUFL has {len(wavelengths)} wavelengths for {raw.shape[-1]} bands."
        )

    raw_to_internal = {
        raw_label: internal_label
        for internal_label, raw_label in enumerate(config.label_ids)
    }
    internal_to_raw = {
        internal_label: raw_label
        for raw_label, internal_label in raw_to_internal.items()
    }
    internal_to_name = {
        internal_label: config.class_names[raw_label]
        for internal_label, raw_label in internal_to_raw.items()
    }
    flat = raw.reshape(-1, raw.shape[-1])
    stats = {
        "mean": flat.mean(axis=0).astype(np.float32),
        "std": (flat.std(axis=0) + 1e-6).astype(np.float32),
    }
    return DatasetBundle(
        name=config.name,
        cube=raw,
        labels=gt,
        class_names=tuple(
            config.class_names[raw_label] for raw_label in config.label_ids
        ),
        label_ids=config.label_ids,
        num_classes=len(config.label_ids),
        wavelengths=wavelengths,
        ignored_labels=config.ignored_labels,
        statistics=stats,
        raw_to_internal=raw_to_internal,
        internal_to_raw=internal_to_raw,
        internal_to_name=internal_to_name,
        name_to_internal={
            name: internal_label for internal_label, name in internal_to_name.items()
        },
        raw_data_path=config.data_path,
        gt_path=config.gt_path,
        prompt_path=config.prompt_path,
        candidate_prompt_rules=config.candidate_prompt_rules,
        normalization=config.normalization,
        encoder=config.encoder,
    )

def load_mat(path: str, key: str = None) -> np.ndarray:
    data = sio.loadmat(path)
    selected = key or [name for name in data if not name.startswith("__")][0]
    return data[selected]


def load_scene(config: DatasetConfig) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    raw = load_mat(config.data_path, config.data_key).astype(np.float32)
    gt = load_mat(config.gt_path, config.gt_key).astype(np.int64)
    if raw.ndim != 3:
        raise ValueError(
            f"{config.name} cube must be H x W x bands; got shape {raw.shape}."
        )
    if gt.ndim != 2 or gt.shape != raw.shape[:2]:
        raise ValueError(
            f"{config.name} ground truth shape {gt.shape} does not match "
            f"cube spatial shape {raw.shape[:2]}."
        )
    if raw.shape[-1] != config.encoder.physical_bands:
        raise ValueError(
            f"{config.name} cube has {raw.shape[-1]} bands but encoder config "
            f"declares {config.encoder.physical_bands}."
        )
    if config.wavelength_count != raw.shape[-1]:
        raise ValueError(
            f"{config.name} wavelength count {config.wavelength_count} does not "
            f"match cube bands {raw.shape[-1]}."
        )
    flat = raw.reshape(-1, raw.shape[-1])
    stats = {
        "mean": flat.mean(axis=0).astype(np.float32),
        "std": (flat.std(axis=0) + 1e-6).astype(np.float32),
    }
    return raw, gt, stats
