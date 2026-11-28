import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from smolvla.data import GOAL_KEYS, LIVE_KEYS, SIZE
from smolvla.independent_data import FIRST_SEED, export, tasks


class IndependentDataTest(unittest.TestCase):
    def test_export_retains_independent_command_and_state_fields(self):
        task = "pilot_m24_bolt_tray"
        submitted = np.array([[0.025, 0, 0, 0, 0, 0, 1.0],
                              [-0.01, 0, 0, 0, 0, 0, 0.0]], dtype=np.float32)
        state = np.zeros((2, 7), dtype=np.float64)
        state[:, 0] = [0.0, 0.021]
        before = np.zeros((2, 6), dtype=np.float64)
        before[:, 0] = [0.0, 0.025]
        goal = np.zeros((SIZE, SIZE, 9), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "episode.npz"
            np.savez_compressed(path, source_task=task, seed=FIRST_SEED, submitted=submitted, state=state,
                                target_before=before, target_after=before + submitted[:, :6],
                                measured_after=state[:, :6] + 0.01, images=np.stack([goal, goal]),
                                goals=goal, instruction=tasks()[task]["instructions"][0], room="office", score=100.0)
            output = root / "dataset"
            report = export([path], output, "pilot-volume:/test/lerobot", ())
            self.assertEqual((report["frames"], report["episodes"], report["task_counts"]), (2, 1, {task: 1}))
            rows = pq.read_table(output / "data").to_pydict()
            np.testing.assert_array_equal(rows["action"], rows["submitted_action"])
            np.testing.assert_allclose(rows["target_before"], before)
            np.testing.assert_allclose(rows["target_after"], before + submitted[:, :6])
            np.testing.assert_allclose(rows["observation.state"], state)
            np.testing.assert_allclose(rows["measured_after"], state[:, :6] + 0.01)
            self.assertTrue(all((output / "videos" / key).is_dir() for key in LIVE_KEYS + GOAL_KEYS))


if __name__ == "__main__":
    unittest.main()
