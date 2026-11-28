import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from smolvla.grasp_vision import CAMERAS, VIEWS, part_candidates, part_follows
from smolvla.safety import HOME_Q
from smolvla.tray_pickup import VerifiedTransport
from smolvla.tray_vision import project


def scene(point):
    frames = {}
    for view, camera in zip(VIEWS, CAMERAS, strict=True):
        image = np.full((144, 256, 3), 65, dtype=np.uint8)
        if point is not None:
            x, y = np.rint(project(point, camera)[0]).astype(int)
            cv2.ellipse(image, (x, y), (5, 4), 0, 0, 360, (180, 165, 160), -1)
            cv2.circle(image, (x + 1, y), 2, (96, 88, 82), -1)
        frames[view] = base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 98])[1])
    return frames


class VerifiedPickupTest(unittest.TestCase):
    def test_multiview_part_must_leave_source_and_follow_predicted_lift(self):
        point = np.array([.72, -.16, -.174])
        tray = np.array([.62, .09, -.183])
        current, goal = scene(point), scene(tray)
        parts = part_candidates(current, goal, tray)
        self.assertEqual(len(parts), 1)
        np.testing.assert_allclose(parts[0].point, point, atol=.012)
        lift = np.array([.008, 0., .065])
        self.assertTrue(part_follows(scene(point + lift), parts[0], lift))
        self.assertFalse(part_follows(current, parts[0], lift))
        self.assertFalse(part_follows({"left": current["left"]}, parts[0], lift))

    def test_rejected_verification_reopens_then_retries_with_policy(self):
        point = np.array([.72, -.16, -.174])
        tray = np.array([.62, .09, -.183])
        obs = {"images": scene(point), "goal": scene(tray), "step": 0, "proprio": {"gripper": .22}}
        planner = VerifiedTransport(tray, obs, HOME_Q, guided=False)
        down = np.diag([1., -1., -1.])
        for step, lift in enumerate((0., .008, .019, .028, .053)):
            palm = point + [0., 0., .107 + lift]
            with patch("smolvla.tray_pickup.palm_kinematics", return_value=(palm, down, None)):
                planner.observe({**obs, "step": step * 8}, HOME_Q, 0.)
        self.assertEqual(planner.phase, "reopen")
        self.assertEqual(planner.waypoints(HOME_Q, HOME_Q, 8, 32)["actions"][0]["gripper"], 1.)
        with patch("smolvla.tray_pickup.palm_kinematics", return_value=(palm, down, None)):
            planner.observe({**obs, "step": 48}, HOME_Q, 1.)
        self.assertEqual(planner.phase, "approach")

    def test_guidance_is_an_optional_pregrasp_stage(self):
        tray = np.array([.62, .09, -.183])
        point = np.array([.72, -.16, -.174])
        obs = {"images": scene(point), "goal": scene(tray)}
        guided = VerifiedTransport(tray, obs, HOME_Q, guided=True)
        self.assertEqual(guided.phase, "guide_transit")
        np.testing.assert_allclose(guided.guide_hover[:2], point[:2], atol=.012)
        self.assertEqual(VerifiedTransport(tray, obs, HOME_Q, guided=False).phase, "approach")

    def test_reopening_refreshes_candidate_from_current_views(self):
        point = np.array([.72, -.16, -.174])
        moved = point + [-.045, .036, 0.]
        tray = np.array([.62, .09, -.183])
        planner = VerifiedTransport(tray, {"images": scene(point), "goal": scene(tray)}, HOME_Q, guided=False)
        planner.phase, planner.attempt_started = "reopen", 32
        planner.observe({"images": scene(moved), "step": 48, "proprio": {"gripper": .9}}, HOME_Q, 1.)
        self.assertEqual(planner.phase, "approach")
        self.assertEqual(len(planner.parts), 1)
        np.testing.assert_allclose(planner.parts[0].point, moved, atol=.012)

    def test_verification_search_accounts_for_rotation_about_closed_palm(self):
        point = np.array([.72, -.16, -.174])
        tray = np.array([.62, .09, -.183])
        obs = {"images": scene(point), "goal": scene(tray), "step": 48, "proprio": {"gripper": .22}}
        planner = VerifiedTransport(tray, obs, HOME_Q, guided=False)
        planner.close_palm = point + [0., 0., .107]
        planner.close_rotation = np.diag([1., -1., -1.])
        planner.start_carry(planner.close_palm + [0., 0., .030], planner.close_rotation)
        planner.attempt_started = 16
        lift = np.array([0., 0., .055])
        tilt = Rotation.from_euler("y", .35).as_matrix()
        palm = planner.close_palm + lift
        with patch("smolvla.tray_pickup.palm_kinematics", return_value=(palm, tilt @ planner.close_rotation, None)), \
                patch("smolvla.tray_pickup.part_follows", return_value=True) as verify:
            planner.observe(obs, HOME_Q, 0.)
        part = planner.parts[0]
        relative = part.point - planner.close_palm
        np.testing.assert_allclose(verify.call_args.args[2], lift + tilt @ relative - relative)
        self.assertEqual(planner.phase, "raise")
