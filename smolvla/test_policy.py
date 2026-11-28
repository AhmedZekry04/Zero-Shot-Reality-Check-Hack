import unittest

import torch

from smolvla.policy import format_chunk


class ActionContractTest(unittest.TestCase):
    def test_receding_prefix_clamps_delta_and_absolute_gripper(self):
        actions = torch.tensor([[0.06, -0.06, 0, 0, 0, 0, 2],
                                [0, 0, 0, 0, 0, 0, -1],
                                [0, 0, 0, 0, 0, 0, 0.4]])
        output = format_chunk(actions, 2)
        self.assertEqual(output, {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [0.05, -0.05, 0, 0, 0, 0], "gripper": 1},
            {"type": "joint_delta", "values": [0, 0, 0, 0, 0, 0], "gripper": 0},
        ]})

    def test_reject_invalid_action_or_prefix(self):
        for chunk, prefix in [(torch.zeros(16, 6), 8), (torch.zeros(20, 7), 17),
                              (torch.full((16, 7), float("nan")), 8)]:
            with self.assertRaises(ValueError):
                format_chunk(chunk, prefix)


if __name__ == "__main__":
    unittest.main()
