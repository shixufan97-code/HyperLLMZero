"""Offline smoke tests: no dataset, GPU, credentials, or paid API required."""
from pathlib import Path
import copy
import itertools
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/c2c_hsi"))
from config import load_experiment_config
from datasets.protocol import indices_hash, stratified_holdout
from datasets.registry import get_dataset_config
from stages.encoders import build_encoder
from stages.evaluation import evaluate_unseen, build_result_report
from stages.cluster_llm import fit_clusters
from stages.llm_client import _resolve_api_key, _provider_settings
from stages.replay_validation import validate_replay_cards, validate_replay_identity


class ReleaseTests(unittest.TestCase):
    def config(self):
        return load_experiment_config(str(ROOT / "configs/experiments/longkou_seed42.json"))

    def test_main_config(self):
        c = self.config()
        self.assertEqual((c.seed, c.microcluster_count, c.cluster_pca_dim), (42, 6, 32))
        self.assertEqual(c.data_protocol, "global_stratified_holdout")
        self.assertEqual((c.vae_epochs, c.classifier_epochs, c.iteration_rounds), (45, 50, 5))

    def test_registry_is_scoped(self):
        self.assertEqual(get_dataset_config("LongKou").label_ids, tuple(range(1, 10)))
        with self.assertRaises(ValueError):
            get_dataset_config("PaviaU")

    def test_reference_split_and_vae_subset(self):
        protocol = json.loads((ROOT / "reproducibility/protocol.json").read_text())
        with np.load(ROOT / "reproducibility/splits/global_split.npz") as data:
            train, test = data["global_train_indices"], data["global_test_indices"]
        self.assertEqual(indices_hash(train, test), protocol["global_split_hash"])
        self.assertEqual(len(np.intersect1d(train, test)), 0)
        with np.load(ROOT / "reproducibility/splits/vae_split.npz") as data:
            vtrain, vval = data["vae_train_indices"], data["vae_val_indices"]
        np.testing.assert_array_equal(np.sort(np.r_[vtrain, vval]), np.sort(train))
        self.assertEqual(len(np.intersect1d(vtrain, vval)), 0)

    def test_stratified_holdout(self):
        labels = np.repeat(np.arange(3), 10)
        a, b = stratified_holdout(labels, np.arange(30), .2, 42)
        self.assertEqual((len(a), len(b)), (24, 6))
        self.assertTrue(np.array_equal(a, stratified_holdout(labels, np.arange(30), .2, 42)[0]))

    def test_published_weight_forward_and_backward(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = build_encoder(get_dataset_config("LongKou").encoder)
        model.load_state_dict(torch.load(self.config().vae_weight_path, map_location="cpu", weights_only=True), strict=True)
        x = torch.randn(2, 1, 272, 9, 9)
        rec, latent, mu, logvar = model.forward_maps(x)
        self.assertEqual(rec.shape, x.shape)
        self.assertEqual(tuple(mu.shape), (2, 128, 9, 9))
        self.assertTrue(torch.isfinite(rec).all())
        ((rec - x) ** 2).mean().backward()
        self.assertTrue(torch.isfinite(model.core.spectral_encoder.conv[0].weight.grad).all())
        with torch.no_grad():
            pooled, _ = model.encode(x)
        self.assertEqual(tuple(pooled.shape), (2, 128))

    def test_microcluster_fit(self):
        rng = np.random.default_rng(42)
        x = np.r_[rng.normal(-3, .1, (20, 8)), rng.normal(3, .1, (20, 8))].astype(np.float32)
        ids, centers, confidence, working = fit_clusters(x, 2, 4, 42)
        self.assertEqual(len(np.unique(ids)), 2)
        self.assertEqual(centers.shape, (2, 4))
        self.assertEqual(working.shape, (40, 4))
        self.assertTrue(np.all((confidence >= 0) & (confidence <= 1)))

    def test_metrics(self):
        result = evaluate_unseen(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0]), [0, 1, 2], {0: "a", 1: "b", 2: "c"})
        self.assertAlmostEqual(result["overall_accuracy"], 4 / 6)
        self.assertAlmostEqual(result["average_accuracy"], 4 / 6)
        self.assertEqual(result["test_sample_count"], 6)

    def test_no_key_fails_without_network(self):
        c = self.config()
        with tempfile.TemporaryDirectory() as tmp:
            c.llm_secrets_path = str(Path(tmp) / "missing.json")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError):
                    _resolve_api_key(c)

    def test_environment_key_and_endpoint(self):
        c = self.config()
        with patch.dict(os.environ, {"LLM_DEEPSEEK_API_KEY": "unit-test-placeholder"}):
            self.assertEqual(_resolve_api_key(c), "unit-test-placeholder")
        self.assertEqual(_provider_settings(c), ("https://api.deepseek.com/chat/completions", "deepseek-chat"))

    def test_reference_groups_and_aggregate(self):
        base = ROOT / "reference_results/LongKou_seed42"
        results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base.glob("group_*/05_result.json"))]
        self.assertEqual(len(results), 84)
        self.assertEqual(sorted(tuple(r["unseen_label_ids"]) for r in results), list(itertools.combinations(range(1, 10), 3)))
        expected = json.loads((base / "summary.json").read_text())["metrics"]
        for metric, value in expected.items():
            self.assertAlmostEqual(float(np.mean([r["final_test_metrics"][metric] for r in results])), value, places=14)

    def test_replay_card_guard(self):
        base = ROOT / "reference_results/LongKou_seed42"
        for path in base.glob("group_*/02_cluster_cards_and_prediction.json"):
            artifact = json.loads(path.read_text(encoding="utf-8"))
            for name in ("primary_stage", "secondary_stage"):
                if artifact.get(name):
                    cards = artifact[name]["cluster_cards"]
                    validate_replay_cards(copy.deepcopy(cards), cards, name)
                    with self.assertRaises(ValueError):
                        validate_replay_cards(cards[:-1], cards, name)

    def test_replay_wrong_seed_rejected(self):
        artifact = json.loads((ROOT / "reference_results/LongKou_seed42/group_01_02_03/02_cluster_cards_and_prediction.json").read_text(encoding="utf-8"))
        c = self.config()
        c.seed = 123
        class Split:
            split_hash = artifact["release_identity"]["global_split_hash"]
        with self.assertRaises(ValueError):
            validate_replay_identity(artifact, c, get_dataset_config("LongKou"), Split())

    def test_partial_report_is_not_complete_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "00_experiment_config.json").write_text(json.dumps({"config": {"seed": 42}, "groups": [[1, 2, 3], [1, 2, 4]]}))
            (path / "group_01_02_03").mkdir()
            (path / "group_01_02_03/05_result.json").write_text(json.dumps({"status": "completed", "final_test_metrics": {k: .5 for k in ["overall_accuracy", "average_accuracy", "kappa", "macro_f1"]}}))
            build_result_report(tmp, "LongKou")
            summary = json.loads((path / "summary.json").read_text())
            self.assertFalse(summary["all_groups_completed"])
            self.assertIsNone(summary["metrics"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
