import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from smolvla.data import (FPS, GOAL_KEYS, LIVE_KEYS, PACK_REVISION, REPO_ID, SIZE, conversion_name,
                          convert, shard_episodes)
from smolvla.real_data import achieved_commands


class ShardTest(unittest.TestCase):
    def test_conversion_cache_name_tracks_shard_set_and_limit(self):
        first = "train_stand_0_25000-25000_part00.npz"
        second = "train_stand_0_25001-25001_part00.npz"
        original = conversion_name([first], 0)
        expanded = conversion_name([first, second], 0)
        self.assertNotEqual(original, expanded)
        self.assertEqual(expanded, conversion_name([second, first], 0))
        self.assertNotEqual(expanded, conversion_name([first, second], 8))

    def test_real_actions_use_clipped_same_episode_motion_and_recorded_gripper(self):
        states = np.zeros((4, 7), dtype=np.float32)
        states[:, 0] = [0, 0.08, 1.5, 1.48]
        source = states.copy()
        source[[0, 2], :6] = states[[1, 3], :6]
        source[:, 6] = [0.2, 0.4, 0.6, 0.8]
        labels, audit = achieved_commands(states, source, np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(labels[:, 0], [0.05, 0, -0.02, 0], atol=1e-7)
        np.testing.assert_array_equal(labels[:, 6], source[:, 6])
        self.assertEqual((audit["clipped_frames"], audit["clipped_joints"], audit["terminal_joint_holds"]),
                         (1, 1, 2))

    def test_rejects_pre_attachment_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stem = "train_stand_0_25000-25000"
            (root / f"{stem}_part00.npz").touch()
            receipt = {"task": "train_stand_0", "noise": 0, "reference_revision": "46885d9",
                       "first": 25000, "last": 25000}
            (root / f"{stem}.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "exact-command training-only receipt"):
                convert(root, root / "dataset")

    def test_episodes_keep_control_labels_and_use_goal_seed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "demo.npz"
            live = np.zeros((3, SIZE, SIZE, 9), dtype=np.uint8)
            goals = np.array([np.full((SIZE, SIZE, 9), n, dtype=np.uint8) for n in (10, 20)])
            acts = np.tile([0.01, 0.02, 0, 0, 0, 0, 0.7], (3, 1))
            props = np.tile([1, 2, 3, 4, 5, 6, 0.3], (3, 1))
            np.savez(path, props=props, acts=acts, eps=[25000, 25000, 25001], imgs=live,
                     instr=["first", "first", "second"], goals=goals, goal_eps=[25001, 25000])
            first, second = shard_episodes(path)
        self.assertEqual((first[0], first[1], second[0], second[1]), (25000, "first", 25001, "second"))
        np.testing.assert_array_equal(first[2], props[:2])
        np.testing.assert_array_equal(second[3], acts[2:])
        np.testing.assert_array_equal(first[5], goals[1])
        np.testing.assert_array_equal(second[5], goals[0])

    def test_lerobot_round_trip(self):
        from lerobot.datasets import LeRobotDataset

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stem = "train_stand_0_25000-25000"
            receipt = {"task": "train_stand_0", "noise": 0, "reference_revision": "46885d9",
                       "contestant_pack": PACK_REVISION, "first": 25000, "last": 25000}
            (root / f"{stem}.json").write_text(json.dumps(receipt))
            colors = np.repeat([40, 80, 120], 3).astype(np.uint8)
            images = np.broadcast_to(colors, (3, SIZE, SIZE, 9)).copy()
            goals = np.broadcast_to(colors + 10, (1, SIZE, SIZE, 9)).copy()
            state = np.zeros((3, 7), dtype=np.float32)
            action = np.full((3, 7), 0.01, dtype=np.float32)
            np.savez(root / f"{stem}_part00.npz", props=state, acts=action, eps=[25000] * 3,
                     imgs=images, instr=["stand the bolt"] * 3, goals=goals, goal_eps=[25000])
            report = convert(root, root / "dataset")
            self.assertEqual(report["source_shards"], [f"{stem}_part00.npz"])
            dataset = LeRobotDataset(REPO_ID, root=root / "dataset", video_backend="pyav",
                                     return_uint8=True, delta_timestamps={"action": [0, 1 / FPS]})
            sample = dataset[0]
            self.assertEqual(sample["task"], "stand the bolt")
            np.testing.assert_array_equal(sample["action"].numpy(), action[:2])
            for i, (live, goal) in enumerate(zip(LIVE_KEYS, GOAL_KEYS)):
                self.assertAlmostEqual(sample[live].float().mean().item(), float(colors[3 * i]), delta=3)
                self.assertAlmostEqual(sample[goal].float().mean().item(), float(colors[3 * i] + 10), delta=3)


if __name__ == "__main__":
    unittest.main()
