import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from smolvla.abs_adapter import AbsoluteUR12eSmolVLA, absolute_request
from smolvla.replay_absolute import lookahead_joint_targets
from smolvla.safety import HOME_Q, safe_delta


class AbsoluteAdapterTest(unittest.TestCase):
    def test_lookahead_shifts_only_joints_and_holds_final_target(self):
        actions = np.arange(28).reshape(4, 7)
        targets = lookahead_joint_targets(actions, 2)
        np.testing.assert_array_equal(targets[:, :6], actions[[2, 3, 3, 3], :6])
        np.testing.assert_array_equal(targets[:, 6], actions[:, 6])
        np.testing.assert_array_equal(lookahead_joint_targets(actions, 0), actions)

    def test_absolute_request_clips_difference_not_position(self):
        predicted = HOME_Q + [0.1, -0.1, 0.002, 0, 0, 0]
        np.testing.assert_allclose(absolute_request(HOME_Q, predicted), [0.05, -0.05, 0.002, 0, 0, 0])

    def test_feedback_and_partial_ack_track_only_applied_safe_deltas(self):
        policy = AbsoluteUR12eSmolVLA()
        policy.policy = Mock()
        policy.prefix, policy.memo, policy.episode = 3, None, None
        positions = np.array([HOME_Q + [offset, 0, 0, 0, 0, 0] for offset in (0.04, 0.03, -0.03)])
        prediction = torch.tensor(np.column_stack([positions, [1.2, 0.6, -0.2]]))
        policy.predict = Mock(side_effect=lambda *_: policy.format_prediction(prediction))
        obs = {"episode_id": "one", "step": 0, "instruction": "test",
               "proprio": {"joint_pos": HOME_Q.tolist(), "gripper": 0.5},
               "images": dict.fromkeys(("wrist", "left", "right"), "unused")}
        refs = [HOME_Q.copy()]
        with patch("smolvla.policy.image_tensor"):
            first = policy.act(obs)
            self.assertIs(policy.act(obs), first)
            for element, position in zip(first["actions"], positions, strict=True):
                expected = safe_delta(refs[-1], absolute_request(refs[-1], position), HOME_Q, feedback=True)
                np.testing.assert_allclose(element["values"], expected)
                refs.append(refs[-1] + expected)
            self.assertEqual([step["gripper"] for step in first["actions"]], [1, 0.6, 0])
            policy.act({**obs, "step": 2})
            np.testing.assert_allclose(policy.target, refs[2])
            policy.act({**obs, "episode_id": "new"})
            np.testing.assert_array_equal(policy.target, HOME_Q)

    def test_rejects_nonfinite_joint_position(self):
        policy = AbsoluteUR12eSmolVLA()
        policy.prefix = 1
        with self.assertRaises(ValueError):
            policy.format_prediction(torch.full((1, 7), float("nan")))
