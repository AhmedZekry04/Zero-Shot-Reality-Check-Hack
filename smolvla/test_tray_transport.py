import base64
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from smolvla.policy import format_chunk
from smolvla.safety import HOME_Q, feedback_demo_delta, palm_kinematics
from smolvla.tray_transport import TrayTransport, TrayTransportPolicy, simple_tray_instruction
from smolvla.tray_vision import BOXES, LEFT, NOMINAL, RIGHT, locate_tray, project, world


class TrayTransportTest(unittest.TestCase):
    def test_instruction_gate_accepts_only_simple_tray_transfers(self):
        for text in ("Put the M24 bolt in the tray.", "Move the nut into the tray.",
                     "Pick up the washer and place it in the tray."):
            self.assertTrue(simple_tray_instruction(text), text)
        for text in ("Pick up the bolt closest to the tray.", "Stand the bolt in the tray.",
                     "Put the bolt in the tray and put the nut into the hole.",
                     "Put the nut near the tray.", "Place the bolt and nut in the tray."):
            self.assertFalse(simple_tray_instruction(text), text)

    def test_grasp_requires_closed_intent_blocked_and_stable_fingers_and_lift(self):
        planner = TrayTransport([.6, .08, -.183])
        down = np.diag([1, -1, -1])
        low, high = np.array([.7, -.1, 0.]), np.array([.7, -.1, .05])
        for palm, grip, request in [(low, .2, 0), (high, .0, 0), (high, .0, 0), (high, .2, 1)]:
            planner.observe_grasp(palm, down, grip, request)
            self.assertEqual(planner.phase, "approach")
        for palm in (low, low, low):
            planner.observe_grasp(palm, down, .2, 0)
            self.assertEqual(planner.phase, "approach")
        planner.observe_grasp(high, down, .21, 0)
        self.assertEqual(planner.phase, "raise")
        self.assertGreater(planner.hover[2], high[2])
        np.testing.assert_allclose(planner.hover[:2], planner.tray[:2])

    def test_palm_jacobian_matches_robot_position(self):
        p, _, jacobian = palm_kinematics(HOME_Q)
        for i, delta in enumerate(np.eye(6) * 1e-6):
            displaced, _, _ = palm_kinematics(HOME_Q + delta)
            np.testing.assert_allclose((displaced - p) / 1e-6, jacobian[:3, i], atol=1e-6)

    def test_gripper_settled_at_its_command_is_not_blocked(self):
        planner = TrayTransport([.6, .08, -.183])
        down = np.diag([1, -1, -1])
        for z in (0., .015, .030, .045):
            planner.observe_grasp(np.array([.7, -.1, z]), down, .20, .20)
        self.assertEqual(planner.phase, "approach")

    def test_hybrid_handoff_tracks_applied_base_prefix_and_limits_new_intent_once(self):
        policy = TrayTransportPolicy()
        policy.policy = Mock()
        policy.memo, policy.episode = None, None
        policy.prefix = policy.feedback_prefix = 8
        policy.predict = Mock(side_effect=lambda *_: format_chunk(
            torch.tensor([[.001, 0, 0, 0, 0, 0, 0]] * 8), 8))
        obs = {"episode_id": "trial", "step": 0, "instruction": "Put the bolt in the tray.",
               "proprio": {"joint_pos": HOME_Q.tolist(), "gripper": .2},
               "images": dict.fromkeys(("left", "wrist", "right"), "unused")}
        with patch("smolvla.policy.image_tensor"), patch(
                "smolvla.tray_transport.locate_tray", return_value=[.6, .08, -.183]):
            first = policy.act(obs)
            self.assertIs(policy.act(obs), first)
            policy.transport.phase = "raise"
            policy.transport.waypoints = Mock(return_value=format_chunk(
                torch.tensor([[.002, 0, 0, 0, 0, 0, 0]]), 1))
            with patch("smolvla.policy.feedback_demo_delta", wraps=feedback_demo_delta) as guard:
                second = policy.act({**obs, "step": 3})
            expected = HOME_Q + np.sum([a["values"] for a in first["actions"][:3]], axis=0)
            np.testing.assert_allclose(policy.target, expected)
            np.testing.assert_allclose(second["actions"][0]["values"],
                                       feedback_demo_delta(expected, [.002, 0, 0, 0, 0, 0], HOME_Q))
            self.assertEqual(guard.call_count, 1)
            self.assertEqual(policy.predict.call_count, 1)
            policy.act({**obs, "episode_id": "new", "instruction": "Insert the bolt in the hole."})
            self.assertIsNone(policy.transport)

    def test_tray_localization_uses_images_and_fails_closed_without_them(self):
        fixture = NOMINAL + [.025, -.02, .08]
        images = {}
        for name, camera in (("left", LEFT), ("right", RIGHT)):
            bgr = np.zeros((144, 256, 3), dtype=np.uint8)
            for box in BOXES:
                pixels, _ = project(world(box, fixture), camera)
                cv2.fillConvexPoly(bgr, cv2.convexHull(np.rint(pixels).astype(np.int32)), (220, 190, 30))
            images[name] = base64.b64encode(cv2.imencode(".jpg", bgr)[1])
        estimated = locate_tray(images, HOME_Q)
        self.assertIsNotNone(estimated)
        np.testing.assert_allclose(estimated, world([-.0735, 0., .004], fixture), atol=.015)
        self.assertIsNone(locate_tray({"left": images["left"]}, HOME_Q))
