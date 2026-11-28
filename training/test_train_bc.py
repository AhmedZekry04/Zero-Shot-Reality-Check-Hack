import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the v13 policy image")
class TrainBCTest(unittest.TestCase):
    def test_mixes_each_batch_and_holds_out_whole_episodes(self):
        from tools.train_lerobot_bc import mixed_indices, split_episodes

        rng = np.random.default_rng(42)
        ids = np.repeat(np.arange(4), 3)
        train, valid = split_episodes(ids, rng)
        self.assertTrue(set(ids[train]).isdisjoint(ids[valid]))
        picks = mixed_indices(train, train, 20, 0.15, rng)
        self.assertEqual(sum(source == 1 for source, _ in picks), 3)
        self.assertTrue(all(i in train for _, i in picks))

    def test_measured_action_chunks_stop_at_episode_boundary(self):
        from tools.train_lerobot_bc import action_chunks

        state = np.ones((3, 7), dtype=np.float32)
        action = state.copy()
        action[:, 0] += [0.025, 0.05, 0.025]
        action[:, 6] = [0.0, 1.0, 0.0]
        targets = action_chunks(action, state, np.array([0, 0, 1]))
        np.testing.assert_allclose(targets[0, :4, 0], [0.5, 1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(targets[0, :4, 6], [0.0, 1.0, 1.0, 1.0])

    def test_clean_delta_chunks_do_not_subtract_measured_state(self):
        from tools.train_lerobot_bc import action_chunks

        state = np.ones((2, 7), dtype=np.float32)
        clean = np.zeros_like(state)
        clean[:, 0] = [0.025, -0.05]
        clean[:, 6] = [0.0, 1.0]
        targets = action_chunks(state, state, np.array([0, 0]), clean_delta=clean)
        np.testing.assert_allclose(targets[0, :3, 0], [0.5, -1.0, 0.0])
        np.testing.assert_array_equal(targets[0, :3, 6], [0.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
