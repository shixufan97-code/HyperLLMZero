"""Refuse to apply archived semantic labels to a different latent partition."""
import hashlib
import math
import numbers


def validate_replay_identity(artifact, config, dataset, global_split):
    identity = artifact.get("release_identity")
    if not identity:
        raise ValueError("Replay requires an artifact with release_identity metadata.")
    expected = {"dataset": dataset.name, "seed": config.seed,
                "microcluster_count": config.microcluster_count,
                "cluster_pca_dim": config.cluster_pca_dim,
                "global_split_hash": global_split.split_hash if global_split else None}
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"Replay identity mismatch: {key}.")
    if config.representation_mode != "vae" or config.evidence_mode != "structured_card":
        raise ValueError("Archived full-method decisions require SS-CAE and structured evidence.")
    digest = hashlib.sha256()
    with open(config.vae_weight_path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if identity.get("vae_weight_sha256") != digest.hexdigest():
        raise ValueError("Replay encoder weight differs from the archived run.")


def validate_replay_cards(current, archived, stage):
    """Tolerate numerical roundoff, not changed identities or evidence fields."""
    def same(left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
        if isinstance(left, numbers.Real) and isinstance(right, numbers.Real):
            return math.isclose(float(left), float(right), rel_tol=1e-4, abs_tol=1e-6)
        return left == right
    if not same(current, archived):
        raise ValueError(f"Replay {stage} evidence differs from the archived partition. "
                         "Do not reuse these labels; run live LLM assignment instead.")
