# -*- coding: utf-8 -*-
"""Thin orchestration layer for the behavior-preserving modular pipeline."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from config import PipelineConfig, save_json, set_seed
from datasets.loader import DatasetBundle
from datasets.protocol import GlobalSplit, get_or_create_global_split
from datasets.registry import get_dataset
from datasets.split import get_or_create_split, standardize_latents
from stages.classifier import predict_probabilities, train_iterative_classifier
from stages.cluster_llm import (
    assignment_coverage,
    build_evidence_prompt,
    compare_with_hidden_truth,
    fit_clusters,
    fit_secondary_partition,
    force_low_confidence_secondary_anchors,
    identify_clusters,
    load_class_prompts,
    merge_cluster_assignments,
    missing_seed_classes,
    plot_clusters,
    prepare_cluster_evidence,
    print_cluster_result,
    reconcile_primary_and_secondary,
)
from stages.evaluation import build_result_report, evaluate_unseen, group_name, print_dataset_average
from stages.replay_validation import validate_replay_identity, validate_replay_cards
from stages.representation import get_representation
from stages.vae_training import train_vae_encoder

def run_pair(
    config: PipelineConfig,
    experiment_dir: str,
    dataset: DatasetBundle,
    cache: Dict[str, np.ndarray],
    global_split: Optional[GlobalSplit] = None,
) -> Dict[str, Any]:
    set_seed(config.seed)
    group_dir = os.path.join(experiment_dir, group_name(config.unseen_label_ids))
    os.makedirs(group_dir, exist_ok=True)
    paths = {
        "prompt": os.path.join(group_dir, "01_llm_prompt.txt"),
        "diagnostic": os.path.join(group_dir, "02_cluster_cards_and_prediction.json"),
        "clusters": os.path.join(group_dir, "03_clusters.png"),
        "sample_artifacts": os.path.join(group_dir, "04_sample_artifacts.npz"),
        "pseudo_label_artifacts": os.path.join(
            group_dir,
            "04_pseudo_label_history.npz",
        ),
        "result": os.path.join(group_dir, "05_result.json"),
    }
    replay_diagnostic = None
    if config.decision_replay_root:
        replay_path = os.path.join(
            config.decision_replay_root,
            group_name(config.unseen_label_ids),
            "02_cluster_cards_and_prediction.json",
        )
        if not os.path.exists(replay_path):
            raise FileNotFoundError(
                f"Decision replay artifact not found: {replay_path}"
            )
        with open(replay_path, "r", encoding="utf-8") as stream:
            replay_diagnostic = json.load(stream)
        validate_replay_identity(replay_diagnostic, config, dataset, global_split)
    raw = dataset.cube
    candidate_names = [
        dataset.internal_to_name[dataset.raw_to_internal[label]]
        for label in config.unseen_label_ids
    ]
    split, split_information = get_or_create_split(
        cache["y"],
        config,
        dataset,
        global_split,
    )
    paths["split_cache"] = split_information["split_file"]
    x = standardize_latents(cache["X"], split)
    discovery_x = x[split.unseen_train]
    hidden_labels = cache["y"][split.unseen_train]

    cluster_ids, centers, membership_confidence, cluster_working_x = fit_clusters(
        discovery_x,
        microcluster_count=config.microcluster_count,
        pca_dim=config.cluster_pca_dim,
        seed=config.seed,
    )
    primary_cluster_ids_for_artifact = cluster_ids.copy()
    primary_membership_for_artifact = membership_confidence.copy()
    cards, selected_spectral_features = prepare_cluster_evidence(
        split.unseen_train,
        x,
        cache,
        raw,
        split,
        cluster_ids,
        centers,
        membership_confidence,
        cluster_working_x,
        config,
        dataset,
    )
    prompt_path = config.prompt_json_path or dataset.prompt_path
    class_prompts = load_class_prompts(prompt_path, candidate_names)
    prompt = build_evidence_prompt(
        config,
        candidate_names,
        class_prompts,
        cards,
        stage="primary (level 1)",
        candidate_prompt_rules=dataset.candidate_prompt_rules,
    )
    with open(paths["prompt"], "w", encoding="utf-8") as stream:
        stream.write("===== PRIMARY (LEVEL 1) =====\n")
        stream.write(prompt)

    raw_response = ""
    parsed = None
    assignments = None
    comparison = None
    llm_attempts = []
    merged_assignments = None
    primary_stage = None
    secondary_stage = None
    if config.call_llm:
        if replay_diagnostic is not None:
            if replay_diagnostic.get("original_unseen_classes") != candidate_names:
                raise ValueError(
                    "Decision replay candidates do not match the current group."
                )
            replay_primary = replay_diagnostic.get("primary_stage") or {}
            validate_replay_cards(cards, replay_primary.get("cluster_cards"), "primary")
            assignments = replay_primary.get("assignments")
            parsed = replay_primary.get("llm_parsed_response")
            raw_response = replay_primary.get("llm_raw_response", "")
            if assignments is None:
                raise ValueError("Decision replay is missing primary assignments.")
            llm_attempts = [{"source": "decision_replay"}]
            print("[decision replay] Reusing baseline primary assignments.")
        else:
            (
                raw_response,
                parsed,
                assignments,
                llm_attempts,
            ) = identify_clusters(
                prompt,
                cards,
                candidate_names,
                class_prompts,
                config,
                dataset.name_to_internal,
                dataset.candidate_prompt_rules,
            )
        primary_coverage = assignment_coverage(
            assignments,
            candidate_names,
            parsed,
        )
        primary_comparison = compare_with_hidden_truth(
            assignments,
            cluster_ids,
            hidden_labels,
            dataset.internal_to_name,
        )
        primary_stage = {
            "selected_spectral_features": selected_spectral_features,
            "cluster_cards": cards,
            "llm_raw_response": raw_response,
            "llm_attempts": llm_attempts,
            "llm_parsed_response": parsed,
            "assignments": assignments,
            "coverage": primary_coverage,
            "prediction_vs_hidden_truth_diagnostic_only": primary_comparison,
        }
        print("\n[level 1: primary clusters]")
        print_cluster_result(candidate_names, primary_comparison)

        missing_reliable = primary_coverage["missing_reliable_evidence"]
        if missing_reliable:
            primary_cluster_ids = cluster_ids.copy()
            primary_assignments = [dict(row) for row in assignments]
            print(
                "[level 2 triggered] No reliable independent anchor for: "
                + ", ".join(missing_reliable)
            )
            (
                secondary_cluster_ids,
                secondary_centers,
                secondary_membership_confidence,
                secondary_names,
                parent_by_secondary,
            ) = fit_secondary_partition(
                discovery_x,
                primary_cluster_ids,
                config.secondary_subclusters_per_primary,
                config.cluster_pca_dim,
                config.seed,
            )
            secondary_cards, secondary_spectral_features = prepare_cluster_evidence(
                split.unseen_train,
                x,
                cache,
                raw,
                split,
                secondary_cluster_ids,
                secondary_centers,
                secondary_membership_confidence,
                discovery_x,
                config,
                dataset,
                secondary_names,
            )
            for card in secondary_cards:
                card["parent_primary_cluster"] = card["cluster"].split(".")[0]
            parent_context = [
                {
                    "parent_cluster": f"cluster{primary}",
                    "primary_predicted_class": primary_assignments[primary][
                        "predicted_class"
                    ],
                    "primary_confidence": primary_assignments[primary]["confidence"],
                    "primary_reliable": primary_assignments[primary][
                        "reliable_for_initialization"
                    ],
                }
                for primary in range(len(primary_assignments))
            ]
            prompt = build_evidence_prompt(
                config,
                candidate_names,
                class_prompts,
                secondary_cards,
                stage="secondary (level 2)",
                missing_reliable_classes=missing_reliable,
                parent_context=parent_context,
                candidate_prompt_rules=dataset.candidate_prompt_rules,
            )
            with open(paths["prompt"], "a", encoding="utf-8") as stream:
                stream.write("\n\n===== SECONDARY (LEVEL 2) =====\n")
                stream.write(prompt)
            if replay_diagnostic is not None:
                replay_secondary = replay_diagnostic.get("secondary_stage")
                if not replay_secondary:
                    raise ValueError(
                        "Current clustering requires level 2, but the decision "
                        "replay artifact has no secondary stage."
                    )
                validate_replay_cards(secondary_cards, replay_secondary.get("cluster_cards"), "secondary")
                secondary_assignments = replay_secondary.get("assignments")
                secondary_parsed = replay_secondary.get("llm_parsed_response")
                secondary_raw_response = replay_secondary.get(
                    "llm_raw_response",
                    "",
                )
                if secondary_assignments is None:
                    raise ValueError(
                        "Decision replay is missing secondary assignments."
                    )
                secondary_attempts = [{"source": "decision_replay"}]
                print("[decision replay] Reusing baseline secondary assignments.")
            else:
                (
                    secondary_raw_response,
                    secondary_parsed,
                    secondary_assignments,
                    secondary_attempts,
                ) = identify_clusters(
                    prompt,
                    secondary_cards,
                    candidate_names,
                    class_prompts,
                    config,
                    dataset.name_to_internal,
                    dataset.candidate_prompt_rules,
                )
            secondary_coverage = assignment_coverage(
                secondary_assignments,
                candidate_names,
                secondary_parsed,
            )
            secondary_comparison = compare_with_hidden_truth(
                secondary_assignments,
                secondary_cluster_ids,
                hidden_labels,
                dataset.internal_to_name,
            )
            (
                cluster_ids,
                centers,
                assignments,
                reconciliation,
            ) = reconcile_primary_and_secondary(
                discovery_x,
                primary_cluster_ids,
                primary_assignments,
                secondary_cluster_ids,
                secondary_assignments,
                parent_by_secondary,
                missing_reliable,
                dataset.name_to_internal,
            )
            forced_anchor_rows = (
                list(replay_secondary.get("forced_low_confidence_anchors") or [])
                if replay_diagnostic is not None
                else []
            )
            still_missing = missing_seed_classes(
                assignments,
                candidate_names,
            )
            if still_missing:
                (
                    secondary_assignments,
                    forced_anchor_rows,
                ) = force_low_confidence_secondary_anchors(
                    secondary_assignments,
                    still_missing,
                    dataset.name_to_internal,
                )
                (
                    cluster_ids,
                    centers,
                    assignments,
                    reconciliation,
                ) = reconcile_primary_and_secondary(
                    discovery_x,
                    primary_cluster_ids,
                    primary_assignments,
                    secondary_cluster_ids,
                    secondary_assignments,
                    parent_by_secondary,
                    missing_reliable,
                    dataset.name_to_internal,
                )
            cluster_working_x = discovery_x
            comparison = compare_with_hidden_truth(
                assignments,
                cluster_ids,
                hidden_labels,
                dataset.internal_to_name,
            )
            secondary_stage = {
                "triggered_by_missing_reliable_classes": missing_reliable,
                "subclusters_per_primary": config.secondary_subclusters_per_primary,
                "selected_spectral_features": secondary_spectral_features,
                "cluster_cards": secondary_cards,
                "llm_raw_response": secondary_raw_response,
                "llm_attempts": secondary_attempts,
                "llm_parsed_response": secondary_parsed,
                "assignments": secondary_assignments,
                "coverage": secondary_coverage,
                "forced_low_confidence_anchors": forced_anchor_rows,
                "prediction_vs_hidden_truth_diagnostic_only": secondary_comparison,
                "parent_child_reconciliation": reconciliation,
                "active_assignments_after_reconciliation": assignments,
                "active_prediction_vs_hidden_truth_diagnostic_only": comparison,
            }
            print("\n[level 2: secondary subclusters]")
            print_cluster_result(candidate_names, secondary_comparison)
            print("[level 2 reconciliation]")
            for row in reconciliation:
                print(
                    f"{row['parent_cluster']}: {row['decision']} | "
                    f"children={row['reliable_child_classes']}"
                )
            if forced_anchor_rows:
                print(
                    "[forced low-confidence anchors] "
                    + " | ".join(
                        f"{row['cluster']}->{row['forced_seed_class']} "
                        f"(LLM={row['llm_predicted_class']}, "
                        f"score={row['llm_class_score']:.3f})"
                        for row in forced_anchor_rows
                    )
                )
            print("\n[active anchors after reconciliation]")
            print_cluster_result(candidate_names, comparison)
        else:
            comparison = primary_comparison
            print("[level 2 skipped] Every candidate has a reliable level-1 anchor.")

        merged_assignments = merge_cluster_assignments(
            assignments,
            candidate_names,
        )
        print(
            "[active reliable clusters] "
            + " | ".join(
                f"{name}={merged_assignments['merged_classes'][name]}"
                for name in candidate_names
            )
        )
        if merged_assignments["ambiguous_clusters"]:
            print(
                "[ambiguous microclusters] "
                + ", ".join(merged_assignments["ambiguous_clusters"])
            )
    else:
        print("\n[cluster identification] Prompt-only mode; LLM was not called.")

    save_json(
        paths["diagnostic"],
        {
            "original_unseen_classes": candidate_names,
            "data_split": split_information,
            "primary_stage": primary_stage,
            "secondary_stage": secondary_stage,
            "active_stage": (
                "primary_plus_accepted_secondary"
                if secondary_stage
                else "primary"
            ),
            "active_assignments": assignments,
            "merged_microclusters": merged_assignments,
            "active_prediction_vs_hidden_truth_diagnostic_only": comparison,
        },
    )
    plot_clusters(
        paths["clusters"],
        discovery_x,
        cluster_ids,
        hidden_labels,
        assignments,
        config.seed,
        dataset.internal_to_name,
    )
    np.savez_compressed(
        paths["sample_artifacts"],
        discovery_indices=split.unseen_train.astype(np.int64),
        discovery_hidden_labels_diagnostic_only=hidden_labels.astype(np.int64),
        primary_cluster_ids=primary_cluster_ids_for_artifact.astype(np.int64),
        primary_membership_confidence=primary_membership_for_artifact.astype(
            np.float32
        ),
        active_cluster_ids=cluster_ids.astype(np.int64),
    )

    if assignments is None:
        result = {
            "status": "prompt_only",
            "unseen_label_ids": list(config.unseen_label_ids),
            "unseen_class_names": candidate_names,
            "data_split": split_information,
            "output_dir": group_dir,
            "saved_files": paths,
        }
        save_json(paths["result"], result)
        return result

    final_missing_seeds = missing_seed_classes(
        assignments,
        candidate_names,
    )
    if final_missing_seeds:
        print(
            "[classification failed] Internal seed-coverage error for: "
            + ", ".join(final_missing_seeds)
        )
        result = {
            "status": "failed_seed_coverage",
            "unseen_label_ids": list(config.unseen_label_ids),
            "unseen_class_names": candidate_names,
            "data_split": split_information,
            "missing_seed_classes": final_missing_seeds,
            "primary_stage": primary_stage,
            "secondary_stage": secondary_stage,
            "output_dir": group_dir,
            "saved_files": paths,
        }
        save_json(paths["result"], result)
        return result

    classifier, iteration_information = train_iterative_classifier(
        x,
        split,
        cluster_working_x,
        cluster_ids,
        centers,
        assignments,
        config,
        dataset.internal_to_name,
        paths["pseudo_label_artifacts"],
    )
    final_test_true = cache["y"][split.final_test]
    unseen_test_mask = np.isin(final_test_true, split.unseen_zero)
    unseen_test_indices = split.final_test[unseen_test_mask]
    test_true = cache["y"][unseen_test_indices]
    test_probabilities = predict_probabilities(
        classifier,
        x[unseen_test_indices],
        config,
    )
    test_pred_local = test_probabilities.argmax(axis=1)
    test_pred = np.asarray(split.unseen_zero, dtype=np.int64)[test_pred_local]
    metrics = evaluate_unseen(
        test_true,
        test_pred,
        split.unseen_zero,
        dataset.internal_to_name,
    )
    np.savez_compressed(
        paths["sample_artifacts"],
        discovery_indices=split.unseen_train.astype(np.int64),
        discovery_hidden_labels_diagnostic_only=hidden_labels.astype(np.int64),
        primary_cluster_ids=primary_cluster_ids_for_artifact.astype(np.int64),
        primary_membership_confidence=primary_membership_for_artifact.astype(
            np.float32
        ),
        active_cluster_ids=cluster_ids.astype(np.int64),
        unseen_test_indices=unseen_test_indices.astype(np.int64),
        y_true=test_true.astype(np.int64),
        y_pred=test_pred.astype(np.int64),
        class_probabilities=test_probabilities.astype(np.float32),
        probability_class_labels=np.asarray(split.unseen_zero, dtype=np.int64),
    )
    print(
        "\n[unseen-only final test] "
        f"OA={metrics['overall_accuracy']:.4f} | "
        f"AA={metrics['average_accuracy']:.4f} | "
        f"Kappa={metrics['kappa']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f}"
    )
    print(
        "[unseen classes] "
        + " | ".join(
            f"{dataset.internal_to_name[label]}="
            f"{metrics['per_class'][dataset.internal_to_name[label]]['accuracy']:.4f}"
            for label in split.unseen_zero
        )
    )
    result = {
        "status": "completed",
        "unseen_label_ids": list(config.unseen_label_ids),
        "unseen_class_names": candidate_names,
        "data_split": split_information,
        "active_cluster_stage": "secondary" if secondary_stage else "primary",
        "primary_stage_coverage": (
            primary_stage["coverage"] if primary_stage else None
        ),
        "secondary_stage_coverage": (
            secondary_stage["coverage"] if secondary_stage else None
        ),
        "cluster_identification": comparison,
        "merged_microclusters": merged_assignments,
        "iterative_pseudo_label_training": iteration_information,
        "final_test_metrics": metrics,
        "output_dir": group_dir,
        "saved_files": paths,
    }
    save_json(paths["result"], result)
    return result

def run_experiment(
    base_config: PipelineConfig,
    groups: Sequence[Tuple[int, ...]],
    run_tag: Optional[str] = None,
    dataset_name: str = "LongKou",
    train_vae: bool = False,
    prepare_only: bool = False,
    resume_completed: bool = False,
) -> str:
    set_seed(base_config.seed)
    dataset = get_dataset(dataset_name)
    stamp = run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = os.path.join(
        base_config.output_root,
        f"iterative_{stamp}__groups_{len(groups):02d}"
        f"__classes{len(groups[0])}__microk{base_config.microcluster_count}",
    )
    os.makedirs(experiment_dir, exist_ok=True)
    save_json(
        os.path.join(experiment_dir, "00_experiment_config.json"),
        {
            "config": asdict(base_config),
            "dataset_name": dataset.name,
            "dataset_class_names": list(dataset.class_names),
            "groups": groups,
            "ablation": {
                "representation_mode": base_config.representation_mode,
                "pca_input_mode": base_config.pca_input_mode,
                "pca_component_count": base_config.pca_component_count,
                "evidence_mode": base_config.evidence_mode,
                "semantic_aligner": base_config.semantic_aligner,
                "classifier_enable_expansion": base_config.classifier_enable_expansion,
            },
            "method": (
                f"{base_config.representation_mode} representation -> "
                f"{base_config.microcluster_count} GMM microclusters -> "
                f"{base_config.evidence_mode} -> {base_config.semantic_aligner} naming -> "
                "conditional local secondary clustering when a reliable class anchor "
                "is missing -> conservative parent/child reconciliation that preserves "
                "primary anchors -> reversible low-confidence child seeds for any "
                "still-missing class -> "
                "same-class merge -> "
                "reliable cores plus small low-weight forced cores -> "
                + (
                    f"{base_config.iteration_rounds}-round high-confidence "
                    "pseudo-label expansion with stable correction of forced seeds -> "
                    if base_config.classifier_enable_expansion else
                    "anchor-only fixed initial cores (no expansion or correction) -> "
                )
                +
                "unseen-only classifier -> closed-set unseen test"
            ),
        },
    )
    global_split = None
    if base_config.data_protocol == "global_stratified_holdout":
        global_split = get_or_create_global_split(dataset, base_config)
        save_json(
            os.path.join(experiment_dir, "00_global_protocol.json"),
            {
                "data_protocol": base_config.data_protocol,
                "global_train_count": len(global_split.train_indices),
                "global_test_count": len(global_split.test_indices),
                "global_split_hash": global_split.split_hash,
                "global_split_cache": global_split.cache_path,
                "vae_split_cache": base_config.vae_split_cache_path,
                "vae_weight": base_config.vae_weight_path,
                "latent_cache": base_config.latent_cache_path,
            },
        )
    if train_vae:
        if global_split is None:
            raise ValueError("--train-vae requires global_stratified_holdout.")
        train_vae_encoder(base_config, dataset, global_split)
    cache = get_representation(base_config, dataset, global_split)
    if prepare_only:
        print(
            "[prepare only] Global split and selected representation cache are ready."
        )
        return experiment_dir
    results = []
    for index, group in enumerate(groups, start=1):
        group_ids = "-".join(f"{label:02d}" for label in group)
        group_classes = " + ".join(
            dataset.internal_to_name[dataset.raw_to_internal[label]]
            for label in group
        )
        print(
            f"\n[group {index}/{len(groups)}] {group_ids}: {group_classes}"
        )
        config = PipelineConfig(**{**asdict(base_config), "unseen_label_ids": tuple(group)})
        if resume_completed:
            result_path = os.path.join(
                experiment_dir, group_name(group), "05_result.json"
            )
            if os.path.isfile(result_path):
                with open(result_path, "r", encoding="utf-8") as stream:
                    existing_result = json.load(stream)
                if existing_result.get("status") == "completed":
                    if tuple(existing_result.get("unseen_label_ids", ())) != tuple(group):
                        raise ValueError(
                            f"Completed result has mismatched group ids: {result_path}"
                        )
                    print("[resume] Reusing completed result; no LLM call.")
                    results.append(existing_result)
                    continue
        try:
            result = run_pair(
                config,
                experiment_dir,
                dataset,
                cache,
                global_split,
            )
        except Exception as exc:
            output_dir = os.path.join(experiment_dir, group_name(group))
            os.makedirs(output_dir, exist_ok=True)
            result = {
                "status": "failed",
                "unseen_label_ids": list(group),
                "unseen_class_names": [
                    dataset.internal_to_name[dataset.raw_to_internal[label]]
                    for label in group
                ],
                "error": f"{type(exc).__name__}: {exc}",
                "output_dir": output_dir,
            }
            save_json(os.path.join(output_dir, "05_result.json"), result)
            if len(groups) == 1:
                raise
            print(f"[group failed] {result['error']}")
        results.append(result)
        build_result_report(experiment_dir, dataset.name)
        print_dataset_average(results)
    if resume_completed:
        build_result_report(experiment_dir, dataset.name)
        print_dataset_average(results)
    return experiment_dir
