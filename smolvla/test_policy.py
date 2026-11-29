import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from smolvla.policy import UR12eSmolVLA, format_chunk
from smolvla.safety import (DRIVE_FEEDFORWARD, FEEDBACK_FLANGE_GAP, FEEDBACK_FLANGE_STEP, FLANGE_STEP,
                            HOME_Q, JOINT_HIGH, JOINT_LOW, MARGIN, box_margin, feedback_demo_delta,
                            joint_origins, safe_delta)
from smolvla.train import collate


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

    def test_command_envelope(self):
        target = HOME_Q.copy()
        for _ in range(100):
            step = safe_delta(target, [0.05, 0.05, -0.05, 0.05, 0, 0], target)
            end = target + step
            self.assertLessEqual(np.linalg.norm(joint_origins(end)[-1] - joint_origins(target)[-1]),
                                 FLANGE_STEP)
            self.assertGreater(box_margin(joint_origins(end)), 0)
            self.assertTrue(np.all(end >= JOINT_LOW + MARGIN - 1e-8))
            self.assertTrue(np.all(end <= JOINT_HIGH - MARGIN + 1e-8))
            target = end

    def test_partial_chunk_advances_only_applied_commands(self):
        policy = UR12eSmolVLA()
        policy.policy = Mock()
        policy.memo, policy.episode = None, None
        policy.predict = Mock(side_effect=lambda *_: format_chunk(
            torch.tensor([[0.001, 0, 0, 0, 0, 0, 0.5]] * 3), 3))
        obs = {"episode_id": "one", "step": 0, "instruction": "test",
               "proprio": {"joint_pos": HOME_Q.tolist(), "gripper": 0.5},
               "images": dict.fromkeys(("wrist", "left", "right"), "unused")}
        with patch("smolvla.policy.image_tensor"):
            first = policy.act(obs)
            self.assertIs(policy.act(obs), first)
            np.testing.assert_array_equal(policy.target, HOME_Q)
            policy.act({**obs, "step": 2})
            np.testing.assert_allclose(policy.target, HOME_Q + [0.002, 0, 0, 0, 0, 0])
            policy.act({**obs, "episode_id": "two"})
            np.testing.assert_array_equal(policy.target, HOME_Q)

    def test_tracking_error_matches_training_after_partial_chunk_and_episode_reset(self):
        policy = UR12eSmolVLA()
        policy.policy = Mock()
        policy.memo, policy.episode = None, None
        policy.feedback_prefix, policy.tracking_error_input = 8, True
        policy.predict = Mock(side_effect=lambda *_: format_chunk(
            torch.tensor([[0.002, 0, 0, 0, 0, 0, 0.5]] * 8), 8))
        measured = HOME_Q - [0.004, 0, 0, 0, 0, 0]
        state = torch.tensor([*measured, 0.5], dtype=torch.float32)
        frame = {"observation.state": state, "task": "test"}
        chunk = policy.act_from_frame(frame, "one", 0, measured)
        target = HOME_Q + np.asarray(chunk["actions"][0]["values"])
        policy.act_from_frame(frame, "one", 1, measured)
        sample = {**frame, "target_before": torch.tensor(target, dtype=state.dtype),
                  "adapter_intent": torch.zeros((8, 7)), "adapter_intent_is_pad": torch.zeros(8, dtype=torch.bool),
                  **dict.fromkeys(("observation.images.camera1", "observation.images.camera2",
                                   "observation.images.camera3"), torch.zeros(3, 1, 1))}
        batch = collate([sample], action_key="adapter_intent", tracking_error_input=True)
        torch.testing.assert_close(policy.predict.call_args.args[0]["observation.state"],
                                   batch["observation.state"][0], rtol=0, atol=0)
        self.assertEqual(frame["observation.state"].shape, (7,))
        policy.act_from_frame(frame, "two", 0, measured)
        torch.testing.assert_close(policy.predict.call_args.args[0]["observation.state"][7:],
                                   torch.tensor(HOME_Q, dtype=state.dtype) - state[:6])

    def test_feedback_cannot_spend_lag_budget_multiple_times_within_chunk(self):
        policy = UR12eSmolVLA()
        policy.policy = Mock()
        policy.memo, policy.episode = None, None
        policy.predict = Mock(return_value=format_chunk(
            torch.tensor([[0.05, 0, 0, 0, 0, 0, 0.5]] * 8), 8))
        obs = {"episode_id": "lag", "step": 0, "instruction": "test",
               "proprio": {"joint_pos": HOME_Q.tolist(), "gripper": 0.5},
               "images": dict.fromkeys(("wrist", "left", "right"), "unused")}
        with patch("smolvla.policy.image_tensor"):
            actions = policy.act(obs)["actions"]
        target = HOME_Q.copy()
        flange = joint_origins(target)[-1]
        for action in actions:
            delta = np.array(action["values"])
            drive = target + (1 + DRIVE_FEEDFORWARD) * delta
            self.assertLessEqual(np.linalg.norm(joint_origins(drive)[-1] - flange), FEEDBACK_FLANGE_GAP + 1e-8)
            self.assertLessEqual(np.linalg.norm(joint_origins(target + delta)[-1] - joint_origins(target)[-1]),
                                 FEEDBACK_FLANGE_STEP)
            target += delta
        self.assertGreater(actions[0]["values"][0], 0)

    def test_feedback_reduces_an_existing_gap(self):
        measured = HOME_Q.copy()
        target = HOME_Q + [0.10, 0, 0, 0, 0, 0]
        delta = safe_delta(target, [0.05, 0, 0, 0, 0, 0], measured, feedback=True)
        self.assertLess(delta[0], 0)

    def test_feedback_intent_replay_matches_sequential_exact_commands(self):
        policy = UR12eSmolVLA()
        policy.policy = Mock()
        policy.memo, policy.episode, policy.feedback_prefix = None, None, 8
        intent = torch.tensor([[0.045, 0, 0, 0, 0, 0, 0.25]] * 8)
        policy.predict = lambda frame, *_: format_chunk(frame, len(frame))
        target = HOME_Q.copy()
        for step in (0, 8, 16):
            measured = target - [0.002, 0, 0, 0, 0, 0]
            chunk = policy.act_from_frame(intent, "test", step, measured)
            np.testing.assert_array_equal(policy.target, target)
            for action in chunk["actions"]:
                expected = feedback_demo_delta(target, intent[0, :6].numpy(), measured)
                actual = np.asarray(action["values"])
                np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
                np.testing.assert_array_equal(actual, actual.astype(np.float32).astype(np.float64))
                self.assertEqual(action["gripper"], 0.25)
                target += actual
            self.assertNotEqual(chunk["actions"][0]["values"][0], intent[0, 0].item())


if __name__ == "__main__":
    unittest.main()
