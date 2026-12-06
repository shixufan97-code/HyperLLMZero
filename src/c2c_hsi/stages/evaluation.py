# -*- coding: utf-8 -*-
"""Evaluation and report output using the unchanged legacy calculations."""

from __future__ import annotations

import os
import csv
import json
from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

def evaluate_unseen(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unseen_zero: Sequence[int],
    internal_to_name: Dict[int, str],
) -> Dict[str, Any]:
    unseen_zero = tuple(int(label) for label in unseen_zero)
    mask = np.isin(y_true, unseen_zero)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.asarray(unseen_zero),
    )
    per_class = {}
    recalls = []
    for label in unseen_zero:
        name = internal_to_name[label]
        mask = y_true == label
        recall = float(np.mean(y_pred[mask] == label))
        recalls.append(recall)
        per_class[name] = {"count": int(mask.sum()), "accuracy": recall}
    return {
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "average_accuracy": float(np.mean(recalls)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=np.asarray(unseen_zero),
                average="macro",
                zero_division=0,
            )
        ),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_true_classes": [internal_to_name[label] for label in unseen_zero],
        "confusion_predicted_classes": [
            internal_to_name[label] for label in unseen_zero
        ],
        "evaluation_scope": "closed_set_unseen_classes_only",
        "test_sample_count": int(len(y_true)),
    }


def group_name(labels: Sequence[int]) -> str:
    label_part = "_".join(f"{label:02d}" for label in labels)
    return f"group_{label_part}"

def build_result_report(
    experiment_dir: str,
    dataset_name: str,
) -> Optional[str]:
    """Portable CSV/JSON export; does not participate in model computation."""
    with open(os.path.join(experiment_dir, "00_experiment_config.json"), encoding="utf-8") as stream:
        experiment = json.load(stream)
    metric_names = ("overall_accuracy", "average_accuracy", "kappa", "macro_f1")
    rows, completed = [], []
    for labels in experiment["groups"]:
        name = group_name(labels)
        path = os.path.join(experiment_dir, name, "05_result.json")
        result = {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as stream:
                result = json.load(stream)
        metrics = result.get("final_test_metrics") or {}
        status = result.get("status", "pending")
        if status == "completed" and all(key in metrics for key in metric_names):
            completed.append(metrics)
        rows.append({"group": name, "status": status,
                     **{key: metrics.get(key, "") for key in metric_names}})
    output_path = os.path.join(experiment_dir, "group_results.csv")
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group", "status", *metric_names])
        writer.writeheader()
        writer.writerows(rows)
    all_complete = len(completed) == len(rows) and bool(rows)
    summary = {
        "dataset": dataset_name,
        "seed": experiment["config"]["seed"],
        "expected_groups": len(rows), "completed_groups": len(completed),
        "all_groups_completed": all_complete,
        "aggregation": "equal-weight mean across combinations within one seed",
        "metric_scale": "fractions, not percentages; kappa on original scale",
        "metrics": ({key: float(np.mean([m[key] for m in completed]))
                     for key in metric_names} if all_complete else None),
    }
    with open(os.path.join(experiment_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return output_path


def print_dataset_average(results: Sequence[Dict[str, Any]]) -> None:
    completed = [
        result for result in results
        if result.get("status") == "completed" and result.get("final_test_metrics")
    ]
    if not completed:
        return

    def mean_metric(name: str) -> float:
        return float(np.mean([
            result["final_test_metrics"][name] for result in completed
        ]))

    print(f"\n[dataset average over {len(completed)} completed groups]")
    print(
        f"Unseen-OA={mean_metric('overall_accuracy'):.4f} | "
        f"Unseen-AA={mean_metric('average_accuracy'):.4f} | "
        f"Unseen-Kappa={mean_metric('kappa'):.4f} | "
        f"Macro-F1={mean_metric('macro_f1'):.4f}"
    )
