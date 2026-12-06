"""Validate the selected release assets; --skip-data needs no dataset download."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import scipy.io as sio
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/c2c_hsi"))
from config import load_experiment_config
from datasets.protocol import indices_hash, stratified_holdout
from datasets.registry import get_dataset_config
from stages.encoders import build_encoder


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def check(skip_data=False):
    config = load_experiment_config(str(ROOT / "configs/experiments/longkou_seed42.json"))
    dataset = get_dataset_config("LongKou")
    protocol = json.loads((ROOT / "reproducibility/protocol.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "reproducibility/splits/global_split.npz", allow_pickle=False) as data:
        train, test = data["global_train_indices"], data["global_test_indices"]
    assert len(train) == 163634 and len(test) == 40908
    assert not len(np.intersect1d(train, test))
    assert indices_hash(train, test) == protocol["global_split_hash"]
    with np.load(ROOT / "reproducibility/splits/vae_split.npz", allow_pickle=False) as data:
        vae_train, vae_val = data["vae_train_indices"], data["vae_val_indices"]
        assert str(data["global_split_hash"].item()) == protocol["global_split_hash"]
    assert not len(np.intersect1d(vae_train, vae_val))
    assert np.array_equal(np.sort(np.concatenate([vae_train, vae_val])), np.sort(train))
    metadata_path = ROOT / "checkpoints/LongKou_seed42/vae_best_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["global_split_hash"] == protocol["global_split_hash"]
    weights = torch.load(config.vae_weight_path, map_location="cpu", weights_only=True)
    build_encoder(dataset.encoder).load_state_dict(weights, strict=True)
    identity = json.loads((ROOT / "reference_results/LongKou_seed42/group_01_02_03/02_cluster_cards_and_prediction.json").read_text(encoding="utf-8"))["release_identity"]
    assert digest(Path(config.vae_weight_path)) == identity["vae_weight_sha256"]
    if not skip_data:
        inputs = json.loads((ROOT / "reproducibility/input_files.json").read_text(encoding="utf-8"))
        for info in inputs.values():
            path = ROOT / info["path"]
            if not path.is_file():
                raise FileNotFoundError(f"Place the downloaded data at: {path}")
            assert digest(path) == info["sha256"], f"Different dataset file: {path.name}"
        content = sio.loadmat(dataset.gt_path)
        arrays = [value for key, value in content.items() if not key.startswith("__")]
        if dataset.gt_key:
            gt = content[dataset.gt_key]
        else:
            assert len(arrays) == 1
            gt = arrays[0]
        labels = gt[~np.isin(gt, dataset.ignored_labels)].astype(np.int64) - 1
        new_train, new_test = stratified_holdout(labels, np.arange(len(labels)), .2, 42)
        assert np.array_equal(new_train, train) and np.array_equal(new_test, test)
        new_vtrain, new_vval = stratified_holdout(labels, train, .1, 43)
        assert np.array_equal(new_vtrain, vae_train) and np.array_equal(new_vval, vae_val)
    print("PASS: checkpoint, metadata, split identities" + (" and downloaded data" if not skip_data else " (dataset check skipped)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-data", action="store_true")
    check(parser.parse_args().skip_data)
