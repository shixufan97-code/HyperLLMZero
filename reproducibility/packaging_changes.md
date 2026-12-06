# Packaging changes and provenance

The release is a separate curated copy. Original working code, experiment outputs, credentials, and data remain untouched.

## Preserved computation

`datasets/loader.py`, `datasets/protocol.py`, `datasets/split.py`, `stages/vae_training.py`, `stages/representation.py`, `stages/cluster_llm.py`, and `stages/classifier.py` are byte-for-byte copies of the selected current modular source. The seven model classes and `global_pool` are extracted verbatim from `train_vae_002_inia.py`; their abstract syntax and outputs with identical weights are checked against the original definitions. Metric definitions are unchanged.

Numerical configuration comes from the actual saved final LongKou seed-42 run. The example single-group default is 3/4/6; all-combinations mode enumerates exactly the original 84 groups. The checkpoint and protocol share the same split hash. The best state is copied unchanged and checked against the best training checkpoint's tensors. Required metadata is extracted to JSON; optimizer state is excluded.

There is no archived source snapshot hash from the original run date. The source mapping describes the current modular implementation and its match to saved parameters/weights, not a claim of historical source byte identity.

## Publication-only changes

1. Relocate source, configs, prompts, weights, and generated output paths to repository-relative locations. Limit the registry to LongKou.
2. Default to the paper's global holdout configuration instead of the legacy per-group baseline.
3. Extract the canonical model without the old standalone trainer, unused loaders, directory creation, or hardcoded paths.
4. Remove the embedded API credential and its fallback. Keep the provider endpoint and environment/ignored-file credential support.
5. Load compact checkpoint metadata from JSON before checking for a legacy companion checkpoint.
6. Replace the machine-specific Node/artifact-library Excel writer with standard CSV/JSON reporting. No training or metric computation is changed by this exporter. Full-run means require every expected group.
7. Protect the published weight from accidental retraining overwrite. Provide a separate configuration for training from scratch.
8. Add identity and evidence checks to optional semantic-decision replay. Live LLM execution is unaffected. Refuse mismatched replay rather than silently reusing labels.
9. Export small historical result records without local absolute paths, hidden-truth diagnostics, private request traces, or raw-response duplication.

## Numerical environment

The inspected workstation uses Python 3.9.25, PyTorch 2.6.0+cu124, NumPy 1.24.0, SciPy 1.6.2, scikit-learn 1.2.1, and Matplotlib 3.6.2. Its SciPy/NumPy combination emits a dependency-range warning. The default `requirements.txt` retains SciPy 1.6.2 and uses compatible NumPy 1.22.4. This dependency pairing was separately checked in an isolated import path without changing the original environment; it reproduced the tested historical partition, evidence and one-group metrics.

Offline model/metric/split tests are run separately from paid API execution. Real-data end-to-end replay checks use the existing historical latent cache. The large latent cache is not redistributed. A trial with SciPy 1.10.1 changed representative evidence and was correctly refused by the replay guard; it is not the selected dependency version. Use live LLM assignment for changed partitions; do not bypass the guard. The reference metrics remain the saved historical measurements.

This package has not retrained the full 45-epoch encoder or rerun all 84 groups through a paid API during curation. The archive contains 84 completed group records. `validation_report.json` records the checks actually performed.
