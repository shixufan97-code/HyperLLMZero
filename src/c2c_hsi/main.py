# -*- coding: utf-8 -*-
"""Command-line entry point for HyperLLMZero."""

from __future__ import annotations

import argparse
import itertools
import os
import sys


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from config import CONFIG_DIR, load_experiment_config  # noqa: E402
from pipeline import run_experiment  # noqa: E402
from datasets.registry import get_dataset_config, get_label_ids  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "HyperLLMZero: SS-LSC for spectral-spatial latent structure construction, "
            "LSSA for LLM-guided semantic anchoring, and pixel-level classifier "
            "training with iterative pseudo-label expansion."
        )
    )
    parser.add_argument(
        "--experiment-config",
        default=os.path.join(
            CONFIG_DIR,
            "experiments",
            "longkou_seed42.json",
        ),
        help="Experiment parameter JSON. CLI options below override its defaults.",
    )
    parser.add_argument(
        "--dataset",
        default="LongKou",
        help=(
            "Dataset name; this release includes LongKou only."
        ),
    )
    parser.add_argument(
        "--unseen-label-ids",
        nargs=3,
        type=int,
        default=None,
        metavar=("CLASS_1", "CLASS_2", "CLASS_3"),
        help="Three unseen raw label ids. Defaults come from the experiment JSON.",
    )
    parser.add_argument(
        "--all-combinations",
        action="store_true",
        help="Enumerate all three-unseen-class combinations for the dataset.",
    )
    parser.add_argument(
        "--include-label-id",
        type=int,
        default=None,
        help=(
            "With --all-combinations, run only combinations containing this "
            "dataset label id."
        ),
    )
    parser.add_argument(
        "--call-llm",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--decision-replay-root",
        default=None,
        help=(
            "Completed run whose per-group semantic decisions are reused. "
            "Intended for downstream-only sensitivity experiments."
        ),
    )
    parser.add_argument("--classifier-epochs", type=int, default=None)
    parser.add_argument("--microclusters", type=int, default=None)
    parser.add_argument("--secondary-subclusters", type=int, default=None)
    parser.add_argument("--iteration-rounds", type=int, default=None)
    parser.add_argument(
        "--classifier-enable-expansion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Disable for Anchor-only: one final MLP fit on fixed initial cores.",
    )
    parser.add_argument(
        "--representation-mode",
        choices=["vae", "pca"],
        default=None,
        help="Full VAE representation or PCA ablation.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=None,
        help="PCA-only ablation dimensionality; omitted keeps the old default.",
    )
    parser.add_argument(
        "--pca-input-mode",
        choices=["spectrum", "patch"],
        default=None,
        help=(
            "PCA input geometry. 'spectrum' preserves the existing center-pixel "
            "path; 'patch' fits PCA to flattened physical-band patches."
        ),
    )
    parser.add_argument(
        "--evidence-mode",
        choices=[
            "structured_card",
            "raw_mean_prototype",
        ],
        default=None,
        help=(
            "Structured evidence card or the minimal raw-mean prototype used "
            "for the full card ablation."
        ),
    )
    parser.add_argument(
        "--semantic-aligner",
        choices=["deepseek", "llm", "tfidf_similarity"],
        default=None,
        help="Evidence-constrained LLM or deterministic non-LLM matching.",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["deepseek", "dashscope"],
        default=None,
    )
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-api-url", default=None)
    parser.add_argument("--llm-api-key-env", default=None)
    parser.add_argument("--llm-secrets-file", default=None)
    parser.add_argument(
        "--llm-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument(
        "--resume-completed",
        action="store_true",
        help="Reuse completed group results in the same run-tag directory; retry only failed or missing groups.",
    )
    parser.add_argument(
        "--train-vae",
        action="store_true",
        help="Train the dataset-level VAE before latent extraction.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare split/VAE/latent and stop before group LLM experiments.",
    )
    parser.add_argument("--prompt-json", default=None)
    parser.add_argument("--vae-weight", default=None)
    parser.add_argument("--latent-cache", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--force-latent-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(os.path.abspath(args.experiment_config))
    dataset_config = get_dataset_config(args.dataset)
    label_ids = get_label_ids(args.dataset)
    if args.all_combinations:
        groups = list(itertools.combinations(label_ids, 3))
        if args.include_label_id is not None:
            if args.include_label_id not in label_ids:
                raise ValueError(
                    f"--include-label-id must be one of {list(label_ids)}."
                )
            groups = [
                group for group in groups if args.include_label_id in group
            ]
    else:
        if args.include_label_id is not None:
            raise ValueError(
                "--include-label-id is only valid with --all-combinations."
            )
        group = tuple(args.unseen_label_ids or config.unseen_label_ids)
        if len(set(group)) != 3 or any(label not in label_ids for label in group):
            raise ValueError(
                f"Three different {args.dataset} label ids in {list(label_ids)} are required."
            )
        groups = [group]

    config.unseen_label_ids = groups[0]
    if args.seed is not None:
        config.seed = args.seed
    if args.call_llm is not None:
        config.call_llm = args.call_llm
    if args.decision_replay_root:
        config.decision_replay_root = os.path.abspath(args.decision_replay_root)
    if args.classifier_epochs is not None:
        config.classifier_epochs = args.classifier_epochs
    if args.microclusters is not None:
        config.microcluster_count = args.microclusters
    if args.secondary_subclusters is not None:
        config.secondary_subclusters_per_primary = args.secondary_subclusters
    if args.iteration_rounds is not None:
        config.iteration_rounds = args.iteration_rounds
    if args.classifier_enable_expansion is not None:
        config.classifier_enable_expansion = args.classifier_enable_expansion
    if args.representation_mode is not None:
        config.representation_mode = args.representation_mode
    if args.pca_components is not None:
        if args.pca_components < 1:
            raise ValueError("--pca-components must be positive.")
        config.pca_component_count = args.pca_components
    if args.pca_input_mode is not None:
        config.pca_input_mode = args.pca_input_mode
    if args.evidence_mode is not None:
        config.evidence_mode = args.evidence_mode
    if args.semantic_aligner is not None:
        config.semantic_aligner = args.semantic_aligner
    if args.llm_provider is not None:
        config.llm_provider = args.llm_provider
    if args.llm_model is not None:
        config.llm_model = args.llm_model
    if args.llm_api_url is not None:
        config.llm_api_url = args.llm_api_url
    if args.llm_api_key_env is not None:
        config.llm_api_key_env = args.llm_api_key_env
    if args.llm_secrets_file is not None:
        config.llm_secrets_path = os.path.abspath(args.llm_secrets_file)
    if args.llm_thinking is not None:
        config.llm_enable_thinking = args.llm_thinking
    if args.force_latent_cache is not None:
        config.force_latent_cache = args.force_latent_cache
    if args.prompt_json:
        config.prompt_json_path = os.path.abspath(args.prompt_json)
    if args.vae_weight:
        config.vae_weight_path = os.path.abspath(args.vae_weight)
    if args.latent_cache:
        config.latent_cache_path = os.path.abspath(args.latent_cache)
    if args.output_root:
        config.output_root = os.path.abspath(args.output_root)

    if args.train_vae:
        published_dir = os.path.abspath(os.path.join(CONFIG_DIR, "..", "checkpoints"))
        if os.path.commonpath([published_dir, os.path.abspath(config.vae_weight_path)]) == published_dir:
            raise ValueError("Do not overwrite the published reference checkpoint. "
                             "Use configs/experiments/longkou_seed42_train.json for training.")

    output = run_experiment(
        config,
        groups,
        args.run_tag,
        args.dataset,
        train_vae=args.train_vae,
        prepare_only=args.prepare_only,
        resume_completed=args.resume_completed,
    )
    print("\n" + "=" * 80)
    print(f"Iterative {args.dataset} experiment finished.")
    print(f"Experiment directory: {output}")
    if args.prepare_only:
        print("Dataset representation preparation completed; no LLM group was run.")
    else:
        print(
            f"Groups: {len(groups)} | unseen classes: {len(groups[0])} | "
            f"primary clusters: {config.microcluster_count} | "
            f"secondary children per primary: {config.secondary_subclusters_per_primary}"
        )
        print("Reports: group_results.csv and summary.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
