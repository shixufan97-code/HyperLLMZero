# HyperLLMZero

Implementation of **Bridging Language Semantics and Spectral–Spatial Structures via LLM-Guided Semantic Anchoring for Zero-Shot Hyperspectral Image Classification**.

## Method and contributions

1. **HyperLLMZero** links general land-cover knowledge to scene-specific spectral–spatial structures discovered from unlabeled hyperspectral data. It combines data-driven structure discovery with knowledge-driven reasoning under a candidate-constrained zero-shot setting.
2. **Spectral–Spatial Latent Structure Construction (SS-LSC)** learns spectral–spatial representations without labels, discovers probabilistic microclusters, and selects representative samples for subsequent semantic reasoning. The microclusters characterize local distributions; they are not assumed to correspond one-to-one with semantic classes.
3. **LLM-Guided Spectral–Spatial Semantic Anchoring (LSSA)** organizes spectral signatures, latent relationships, and spatial morphology into structured evidence cards. An LLM interprets the cards with candidate-class priors, and a reliability screen selects semantic anchors from the assignments. The anchors initialize a pixel-level classifier, whose training set is then extended through confidence- and consistency-guided iterative pseudo-label expansion.

## Release scope

This repository provides the **main HyperLLMZero implementation for WHU-Hi-LongKou with seed 42**, including all **84** combinations of three unseen classes and their archived results. The paper evaluates 333 combinations per seed across LongKou, Pavia University, and MUUFL Gulfport, for 999 evaluations across three seeds. This release does not contain that full benchmark, the six competing-method implementations, or the complete ablation experiments. See [中文使用说明](使用说明.md).

## Repository layout

```text
run.py                         Command-line entry point
src/c2c_hsi/
  models/ss_cae.py              Spectral–spatial autoencoder used by SS-LSC
  stages/vae_training.py        Unsupervised representation learning in SS-LSC
  stages/cluster_llm.py         SS-LSC microclusters and representatives; LSSA cards and anchors
  stages/llm_client.py          Provider interface, environment-based credentials
  stages/classifier.py          Anchor-initialized training and iterative pseudo-label expansion
  datasets/                    Loading, global holdout, and group views
  pipeline.py                  Stage orchestration
configs/                       LongKou and seed-42 experiment settings
prompts/LongKou/                Manually compiled class priors
checkpoints/LongKou_seed42/     Original best weight and compact metadata
reproducibility/                Source mapping, input hashes, reference splits
reference_results/             Archived metrics and semantic decisions, 84 groups
scripts/                       Input checking and result summarization
tests/                         Offline smoke tests
DATA/                          Dataset placement instructions, no raw data
```

The source path `src/c2c_hsi/`, checkpoint filenames, and command-line flags retain their original names for compatibility. SS-LSC refers to the full structure-construction module, not just its autoencoder.

## Setup

Use Python 3.9. Install a PyTorch 2.6 build suitable for your CPU/CUDA environment, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/check_inputs.py --skip-data
python run.py --help
```

The portable dependency set and the original workstation environment are distinguished in [reproducibility/packaging_changes.md](reproducibility/packaging_changes.md). Numerical library versions and hardware can affect representative selection and clustering. The archived metrics are historical results, not a guarantee of bit-identical reruns.

## Data

Obtain WHU-Hi-LongKou from its dataset provider, respecting its terms. Place the two original MATLAB files at:

```text
DATA/WHU-Hi/Matlab_data_format/WHU-Hi-LongKou/WHU_Hi_LongKou.mat
DATA/WHU-Hi/Matlab_data_format/WHU-Hi-LongKou/WHU_Hi_LongKou_gt.mat
```

Then run:

```bash
python scripts/check_inputs.py
```

This checks the input hashes, seed-42 stratified split, training/validation index sets, and the checkpoint architecture and split identity. If a provider has repackaged the MAT files, byte hashes can differ even when arrays are equivalent; inspect such differences rather than silently accepting another scene.

The protocol uses globally stratified 80% training-pool / 20% held-out center pixels. Each group takes its three-class discovery pool from the global training pool. Their labels are withheld from semantic assignment and classifier training. Seen-class training labels provide reference prototypes. Patches use full-scene spectral-spatial context and may overlap across training/test centers; this is not a spatially disjoint protocol. Hidden labels in runtime diagnostics are used for evaluation only, not to supervise the method.

## LLM credentials

The default endpoint remains `https://api.deepseek.com/chat/completions`, with model `deepseek-chat`. No key is embedded. Set `LLM_DEEPSEEK_API_KEY` locally:

```powershell
# PowerShell: the placeholder below is not a real key.
$env:LLM_DEEPSEEK_API_KEY = "YOUR_API_KEY"
```

```bash
# Bash
export LLM_DEEPSEEK_API_KEY="YOUR_API_KEY"
```

Alternatively, copy `configs/llm_api_keys.example.json` to `.secrets/llm_api_keys.json` and fill it locally. The `.secrets` directory is ignored. Do not commit credentials, `.env` files, API traces containing credentials, or private endpoint URLs. A live experiment transmits evidence and class priors to the selected provider and incurs API costs. Retries can also incur costs.

## Run the main method

Run commands below from the repository root. Default paths are resolved relative to this root, not the original author's machine.

First extract latent representations using the bundled checkpoint for the spectral–spatial autoencoder in SS-LSC. This step does not call the LLM:

```bash
python run.py --prepare-only --run-tag prepare_seed42
```

Run one example combination, using raw class IDs 3, 4, and 6:

```bash
python run.py --unseen-label-ids 3 4 6 --run-tag example_seed42
```

Run all 84 combinations:

```bash
python run.py --all-combinations --run-tag all84_seed42
```

After an interruption, use the same tag and configuration:

```bash
python run.py --all-combinations --run-tag all84_seed42 --resume-completed
```

Do not reuse a run tag after changing experimental parameters. The resume option skips completed groups; it is not a configuration-migration tool. This curated configuration is for seed 42 only. Changing the seed requires separate split, weight, latent-cache, and output paths and retraining the encoder.

Runtime outputs go to `outputs/LongKou_seed42/`; latent caches go to `cache/LongKou_seed42/`. Both are ignored by Git. Each completed group has its prompt, evidence/decisions, evaluation JSON, and prediction artifacts. CSV/JSON reports replace the original machine-specific Excel exporter:

```bash
python scripts/summarize_results.py outputs/LongKou_seed42/iterative_all84_seed42__groups_84__classes3__microk6
```

The summarizer refuses to report a full-run aggregate if any expected group is missing or incomplete. It averages combinations equally within the seed. Metric values in JSON/CSV are fractions; multiply OA, AA, and Macro-F1 by 100 for percentages. Kappa is stored on its original scale.

## Train the SS-LSC autoencoder from scratch

Use the separate training configuration so the published reference checkpoint is not overwritten:

```bash
python run.py --experiment-config configs/experiments/longkou_seed42_train.json --train-vae --prepare-only --run-tag retrain_seed42
python run.py --experiment-config configs/experiments/longkou_seed42_train.json --all-combinations --run-tag retrained_all84_seed42
```

The training configuration preserves the main numerical hyperparameters and uses separate generated weight/latent paths. Do not add `--train-vae` to the second command unless you intend to train again. The included model weight is only the original best state; optimizer state is not included, so this release does not provide an exact interrupted-training resume checkpoint.

## Archived results and decision replay

`reference_results/LongKou_seed42/` contains all 84 historical group metrics and label-free evidence/semantic decisions. They are reference records, not a substitute for running inference. The within-seed mean values are:

| OA (%) | AA (%) | Kappa | Macro-F1 (%) |
| --- | --- | --- | --- |
| 65.4941 | 56.1390 | 0.408907 | 50.4150 |

These numbers are **seed 42 only**, not the paper's mean and sample standard deviation over seeds 42, 123, and 2024. A single seed does not estimate cross-seed variation.

The optional `--decision-replay-root reference_results/LongKou_seed42` loads archived assignments without contacting the LLM. It is only valid for matching historical partitions: dataset/seed/split/weight identity and rebuilt evidence cards are checked before labels are reused. If those checks fail, stop replay and use live assignment; do not disable the checks or apply old cluster labels to changed clusters. Even the same seed may yield different representatives under a different numerical stack. Retrained encoders must not use the archived decisions. Current hosted LLM aliases can also change, and temperature zero does not ensure identical semantic responses.

The implementation includes switches used by the paper's three ablations: patch-PCA representations in SS-LSC, simplified spectral evidence in LSSA, and TF-IDF matching in place of LLM-based semantic assignment. The release does not include the paper's full ablation runs. A fixed-anchor training switch is retained for compatibility but is not one of the reported ablations in the current manuscript.

## Source provenance and license

The selected encoder is extracted from **`train_vae_002_inia.py`**, not a similarly named training file. The selected main configuration is the saved final global-80 seed-42 run, not `current_baseline.json`. Source hashes and packaging changes are recorded under `reproducibility/`. Numerical algorithm modules are preserved; packaging changes isolate the model, relocate paths, remove the credential fallback, provide portable reports, and validate replay.

No third-party baseline repository or dataset is redistributed here. An open-source license has not been selected in this release; the repository owner must choose the appropriate license before granting reuse rights. See [NOTICE.md](NOTICE.md).
