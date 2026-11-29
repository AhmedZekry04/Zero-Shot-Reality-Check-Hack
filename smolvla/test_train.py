import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from smolvla.train import phase_query_weights, save_weights


class PhaseSamplingTest(unittest.TestCase):
    def test_weights_cover_transition_chunks_and_restart_each_episode(self):
        episodes = [{"dataset_from_index": 0, "dataset_to_index": 81},
                    {"dataset_from_index": 81, "dataset_to_index": 90}]
        grips = [1.] * 20 + [0.] * 50 + [1.] * 20
        weights, counts = phase_query_weights(episodes, 8, grips)
        self.assertEqual(counts, [3, 4, 2, 4])
        phases = [0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 0, 0]
        torch.testing.assert_close(weights, torch.tensor([counts[i] ** -.5 for i in phases], dtype=torch.double))


class CheckpointTest(unittest.TestCase):
    def test_checkpoint_is_portable_without_mutating_live_model_config(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            base = root / "base"
            (base / "vlm").mkdir(parents=True)
            (base / "vlm" / "tokenizer.json").write_text("{}")
            (base / "vlm" / "model.safetensors").touch()
            weights = root / "checkpoints" / "step-000875" / "weights"
            policy, pre, post = Mock(), Mock(), Mock()
            policy.config = SimpleNamespace(vlm_model_name=str(base / "vlm"))

            def save_policy(path):
                path.mkdir(parents=True)
                (path / "config.json").write_text(json.dumps(vars(policy.config)))

            def save_processor(path, config_filename):
                (path / config_filename).write_text(json.dumps({"steps": [
                    {"registry_name": "tokenizer_processor", "config": {"tokenizer_name": str(base / "vlm")}},
                ]}))

            policy.save_pretrained.side_effect = save_policy
            pre.save_pretrained.side_effect = save_processor
            save_weights(policy, pre, post, base, weights)

            self.assertEqual(policy.config.vlm_model_name, str(base / "vlm"))
            self.assertEqual(json.loads((weights / "config.json").read_text())["vlm_model_name"], "vlm")
            processor = json.loads((weights / "policy_preprocessor.json").read_text())["steps"][0]
            self.assertEqual(processor["config"]["tokenizer_name"], "vlm")
            self.assertTrue((weights / "vlm" / "tokenizer.json").is_file())
            self.assertFalse((weights / "vlm" / "model.safetensors").exists())
