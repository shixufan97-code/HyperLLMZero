# -*- coding: utf-8 -*-
"""Current LongKou split and split-cache behavior, moved without algorithm changes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from config import PipelineConfig
from datasets.loader import DatasetBundle
from datasets.protocol import GlobalSplit

@dataclass
class PairSplit:
    unseen_zero: Tuple[int, ...]
    seen_train: np.ndarray
    seen_val: np.ndarray
    unseen_train: np.ndarray
    final_test: np.ndarray

def split_pair(
    labels: np.ndarray,
    config: PipelineConfig,
    dataset: DatasetBundle,
) -> PairSplit:
    unseen_zero = tuple(
        dataset.raw_to_internal[label] for label in config.unseen_label_ids
    )
    rng = np.random.default_rng(config.seed)
    seen_train, seen_val, unseen_train, final_test = [], [], [], []
    for label in range(dataset.num_classes):
        indices = rng.permutation(np.where(labels == label)[0])
        test_count = max(1, round(len(indices) * config.test_ratio))
        final_test.append(indices[:test_count])
        remaining = indices[test_count:]
        if label in unseen_zero:
            unseen_train.append(remaining)
        else:
            val_count = max(1, round(len(remaining) * config.seen_val_ratio))
            seen_val.append(remaining[:val_count])
            seen_train.append(remaining[val_count:])
    return PairSplit(
        unseen_zero=unseen_zero,
        seen_train=np.concatenate(seen_train),
        seen_val=np.concatenate(seen_val),
        unseen_train=np.concatenate(unseen_train),
        final_test=np.concatenate(final_test),
    )


def standardize_latents(x: np.ndarray, split: PairSplit) -> np.ndarray:
    mean = x[split.seen_train].mean(axis=0)
    std = x[split.seen_train].std(axis=0) + 1e-6
    return ((x - mean) / std).astype(np.float32)


def describe_split(
    split: PairSplit,
    labels: np.ndarray,
    path: str,
    dataset: DatasetBundle,
) -> Dict[str, Any]:
    def describe(indices: np.ndarray) -> Dict[str, Any]:
        values, counts = np.unique(labels[indices], return_counts=True)
        return {
            "size": int(len(indices)),
            "class_counts": {
                dataset.internal_to_name[int(value)]: int(count)
                for value, count in zip(values, counts)
            },
        }

    unseen_test = split.final_test[np.isin(labels[split.final_test], split.unseen_zero)]
    return {
        "unseen_train": describe(split.unseen_train),
        "unseen_test": describe(unseen_test),
        "split_file": path,
    }


def split_cache_path(config: PipelineConfig) -> str:
    group = "_".join(f"{label:02d}" for label in config.unseen_label_ids)
    test_percent = round(config.test_ratio * 100)
    val_percent = round(config.seen_val_ratio * 100)
    return os.path.join(
        config.split_cache_dir,
        f"group_{group}__seed{config.seed}__test{test_percent}__val{val_percent}.npz",
    )


def get_or_create_split(
    labels: np.ndarray,
    config: PipelineConfig,
    dataset: DatasetBundle,
    global_split: Optional[GlobalSplit] = None,
) -> Tuple[PairSplit, Dict[str, Any]]:
    if config.data_protocol == "global_stratified_holdout":
        if global_split is None:
            raise ValueError("Global protocol requires a GlobalSplit.")
        unseen_zero = tuple(
            dataset.raw_to_internal[label] for label in config.unseen_label_ids
        )
        train_labels = labels[global_split.train_indices]
        split = PairSplit(
            unseen_zero=unseen_zero,
            seen_train=global_split.train_indices[
                ~np.isin(train_labels, unseen_zero)
            ],
            seen_val=np.asarray([], dtype=np.int64),
            unseen_train=global_split.train_indices[
                np.isin(train_labels, unseen_zero)
            ],
            final_test=global_split.test_indices,
        )
        unseen_test_count = int(
            np.isin(labels[split.final_test], split.unseen_zero).sum()
        )
        print(
            "[group view] global80 discovery="
            f"{len(split.unseen_train)} | isolated unseen test={unseen_test_count}"
        )
        information = describe_split(
            split,
            labels,
            global_split.cache_path,
            dataset,
        )
        information.update(
            {
                "protocol": config.data_protocol,
                "global_split_hash": global_split.split_hash,
                "seen_reference_size": int(len(split.seen_train)),
                "global_test_size": int(len(split.final_test)),
            }
        )
        return split, information

    path = split_cache_path(config)
    split = None
    if os.path.exists(path):
        try:
            cached = np.load(path)
            valid = bool(
                int(cached["num_samples"]) == len(labels)
                and int(cached["gt_mtime_ns"]) == os.stat(dataset.gt_path).st_mtime_ns
                and int(cached["seed"]) == config.seed
                and np.array_equal(
                    cached["unseen_label_ids"],
                    np.asarray(config.unseen_label_ids, dtype=np.int64),
                )
                and np.isclose(float(cached["test_ratio"]), config.test_ratio)
                and np.isclose(float(cached["seen_val_ratio"]), config.seen_val_ratio)
            )
            if valid:
                split = PairSplit(
                    unseen_zero=tuple(
                        dataset.raw_to_internal[label]
                        for label in config.unseen_label_ids
                    ),
                    seen_train=cached["seen_train_indices"],
                    seen_val=cached["seen_val_indices"],
                    unseen_train=cached["unseen_train_indices"],
                    final_test=cached["final_test_indices"],
                )
                print(f"[split] Reusing cached split: {path}")
        except (KeyError, OSError, ValueError):
            split = None

    if split is None:
        split = split_pair(labels, config, dataset)
        os.makedirs(config.split_cache_dir, exist_ok=True)
        np.savez_compressed(
            path,
            seen_train_indices=split.seen_train,
            seen_val_indices=split.seen_val,
            unseen_train_indices=split.unseen_train,
            final_test_indices=split.final_test,
            unseen_label_ids=np.asarray(config.unseen_label_ids, dtype=np.int64),
            seed=np.asarray(config.seed, dtype=np.int64),
            test_ratio=np.asarray(config.test_ratio, dtype=np.float64),
            seen_val_ratio=np.asarray(config.seen_val_ratio, dtype=np.float64),
            num_samples=np.asarray(len(labels), dtype=np.int64),
            gt_mtime_ns=np.asarray(os.stat(dataset.gt_path).st_mtime_ns, dtype=np.int64),
            latent_cache_path=np.asarray(os.path.abspath(config.latent_cache_path)),
        )
        print(f"[split] Created and cached split: {path}")

    unseen_test_count = int(
        np.isin(labels[split.final_test], split.unseen_zero).sum()
    )
    print(
        "[split] "
        f"unseen_train={len(split.unseen_train)} | "
        f"unseen_test={unseen_test_count}"
    )
    return split, describe_split(split, labels, path, dataset)
