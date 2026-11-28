"""Run unit tests in v13; set RC_TEST_ENGINE to also exercise the live eight-task HTTP path."""
from __future__ import annotations

import os
import json
from pathlib import Path
import tempfile
import unittest

from .suite import DEFAULT_SEEDS, MOCK, PACK, PUBLIC, suite_mean, summarize


class EvaluationTest(unittest.TestCase):
    def test_summary_includes_failed_repetitions(self):
        rows = [dict(task="a", score=80.0, success=True), dict(task="a", score=5.0, success=False),
                dict(task="b", score=12.0, success=False)]
        scores = summarize(rows)
        self.assertEqual(scores["a"], {"repetitions": 2, "completion_rate": 0.5, "mean_points": 42.5})
        self.assertEqual(suite_mean(scores, ("a", "b")), 27.25)
        self.assertIsNone(suite_mean(scores, ("a", "b", "c")))

    def test_chunk_networks_accept_noncontiguous_batches(self):
        import torch

        from policy.goal_net import GOAL_ARCHES, make_network
        from policy.net import ACT_DIM, CHUNK, IMG_H, IMG_W, PROP_DIM

        im = torch.zeros(2, IMG_H, IMG_W, 9).permute(0, 3, 1, 2)
        prop = torch.zeros(2, PROP_DIM)
        with torch.inference_mode():
            self.assertEqual(make_network("bc").eval()(im, prop).shape, (2, CHUNK, ACT_DIM))
            for arch in GOAL_ARCHES:
                with self.subTest(arch=arch):
                    net = make_network(arch).eval()
                    out = net(im, prop, torch.ones_like(im))
                    self.assertEqual(out.shape, (2, CHUNK, ACT_DIM))
                    self.assertTrue(torch.isfinite(out).all())
                    self.assertFalse(torch.allclose(out, net(im, prop, torch.zeros_like(im))))

    def test_demonstration_goal_alignment_across_tasks(self):
        import numpy as np

        from tools.train_bc import load

        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"demo{i}.npz" for i in range(2)]
            for i, path in enumerate(paths):
                np.savez(path, imgs=np.zeros((3, 1)), props=np.zeros((3, 1)), acts=np.zeros((3, 1)),
                         instr=np.full(3, "place"), eps=[100, 100, 101],
                         goals=[[i * 10 + 1], [i * 10]], goal_eps=[101, 100])
            data = load(paths, uses_goal=True)
            self.assertEqual(data["eps"].tolist(), [0, 0, 1, 2, 2, 3])
            self.assertEqual(data["goals"][data["eps"]].ravel().tolist(), [0, 0, 1, 10, 10, 11])
            self.assertNotIn("goals", load(paths))

    def test_training_pack_is_disjoint_and_engine_loadable(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from .training_pack import FIRST_SEED, LAST_SEED, pack, write_pack

        def composition(task):
            parts = {p["id"]: p["part"] for p in task["parts"]}
            return (tuple(sorted(parts.values())),
                    tuple(sorted((parts[g["part"]], g.get("seat", ""),
                                  parts.get(g.get("on"), ""), g.get("pose", "")) for g in task["goals"])))

        mock = json.loads((PACK / "suite.json").read_text())["tasks"]
        synthetic = pack()["tasks"]
        self.assertFalse({composition(t) for t in mock} & {composition(t) for t in synthetic})
        self.assertFalse(set(MOCK + PUBLIC) & {t["task_id"] for t in synthetic})
        start, end = map(int, DEFAULT_SEEDS.split("-"))
        self.assertFalse(set(range(start, end + 1)) & set(range(FIRST_SEED, LAST_SEED + 1)))
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(load_packs(write_pack(Path(directory)), builtin_catalog()),
                             sorted(t["task_id"] for t in synthetic))

    def test_chunk_targets_do_not_cross_episode_boundaries(self):
        import numpy as np

        from policy.net import MAX_STEP
        from tools.train_bc import chunk_targets

        actions = np.array([[MAX_STEP] * 6 + [g] for g in (0, 1, 0)])
        targets = chunk_targets(actions, np.array([3, 3, 4]))
        np.testing.assert_array_equal(targets[0, :2, :6], 1)
        np.testing.assert_array_equal(targets[0, 2:, :6], 0)
        np.testing.assert_array_equal(targets[0, 1:, 6], 1)
        np.testing.assert_array_equal(targets[2, 1:, 6], 0)

    @unittest.skipUnless(os.getenv("RC_TEST_ENGINE"), "live engine not configured")
    def test_schema_v3_http_path_all_tasks(self):
        from .eval import evaluate, example_policy

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            repo, weights = example_policy(work)
            try:
                result = evaluate(os.environ["RC_TEST_ENGINE"], repo, weights, list(PUBLIC + MOCK), [9000], work, 3)
            except BaseException:
                for path in sorted(work.glob("*.log")):
                    print(path.name, path.read_text()[-3000:])
                raise
        self.assertEqual(tuple(result["tasks"]), PUBLIC + MOCK)
        self.assertEqual(len(result["episodes"]), 8)
        self.assertTrue(all(row["steps"] == 3 and row["end_reason"] == "step_limit" for row in result["episodes"]))
        self.assertEqual(result["failures"], {})
        self.assertEqual(result["act"]["calls"], 24)
