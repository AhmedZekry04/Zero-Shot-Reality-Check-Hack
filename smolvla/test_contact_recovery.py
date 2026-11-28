import unittest
from unittest.mock import Mock, patch

import numpy as np

from smolvla.contact_recovery import ContactRecoveryTrayPolicy, contact_lag
from smolvla.safety import HOME_Q, feedback_demo_delta, palm_kinematics


class ContactRecoveryTest(unittest.TestCase):
    def test_lag_trigger_requires_low_palm_and_nontrivial_lag(self):
        target = HOME_Q + [.021, 0., 0., 0., 0., 0.]
        self.assertTrue(contact_lag(HOME_Q, target, .03))
        self.assertFalse(contact_lag(HOME_Q, target, .2))
        self.assertFalse(contact_lag(HOME_Q, HOME_Q, .03))

    def test_recovery_synchronizes_applied_prefix_and_limits_once(self):
        policy = ContactRecoveryTrayPolicy()
        policy.episode = "trial"
        policy.feedback_prefix = policy.prefix = 8
        policy.target = HOME_Q.copy()
        policy.pending = [np.array([.004, 0., 0., 0., 0., 0.])] * 8
        policy.memo = ("trial", 0, {"actions": [{"gripper": .31}] * 8})
        policy.predict = Mock()
        obs = {"episode_id": "trial", "step": 4, "proprio": {"joint_pos": HOME_Q, "gripper": .2}}
        palm, rotation, jacobian = palm_kinematics(HOME_Q)
        palm[2] = .03
        with patch("smolvla.contact_recovery.palm_kinematics", return_value=(palm, rotation, jacobian)), \
                patch("smolvla.policy.feedback_demo_delta", wraps=feedback_demo_delta) as limit:
            actions = policy.act(obs)["actions"]
            self.assertIs(policy.act(obs)["actions"], actions)
        np.testing.assert_allclose(policy.target, HOME_Q + [.016, 0., 0., 0., 0., 0.])
        self.assertEqual(len(actions), 4)
        self.assertEqual(limit.call_count, 4)
        self.assertTrue(all(action["gripper"] == .31 for action in actions))
        self.assertLess(abs(sum(action["values"][0] for action in actions) + .016), .016)
        policy.predict.assert_not_called()
