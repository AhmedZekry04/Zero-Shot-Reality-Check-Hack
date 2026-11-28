"""Run unit tests in v13; set RC_TEST_ENGINE to also exercise the live eight-task HTTP path."""
from __future__ import annotations

import os
import json
from pathlib import Path
import tempfile
import unittest

from .suite import DEFAULT_SEEDS, MOCK, PACK, PUBLIC, suite_mean, summarize


class EvaluationTest(unittest.TestCase):
    def test_safety_freeze_rejects_ordinary_and_mixed_receipts(self):
        from infra.collection import committed_dataset

        expected = {"engine_revision": "pinned", "policy_image": "v13", "safety_stop": "enforce",
                    "safe_motion_version": 2}
        with tempfile.TemporaryDirectory() as path:
            demos = Path(path)
            receipt = demos / "safe.json"
            row = {"task": "bolt_to_tray", "episodes": 1, "frames": 5}
            receipt.write_text(json.dumps({**row, **expected}))
            (demos / "safe_part00.npz").touch()
            self.assertEqual(committed_dataset(demos, expected)["episodes"], 1)
            mixed = demos / "mixed.json"
            (demos / "mixed_part00.npz").touch()
            for settings in ({}, {**expected, "safety_stop": "measure"},
                             {**expected, "engine_revision": "old"}, {**expected, "safe_motion_version": 1}):
                mixed.write_text(json.dumps({**row, **settings}))
                with self.assertRaisesRegex(ValueError, "different collection settings"):
                    committed_dataset(demos, expected)
                self.assertEqual(committed_dataset(demos)["episodes"], 2)

    def test_dagger_masks_actions_after_learner_divergence(self):
        import numpy as np

        from tools.train_bc import chunk_label_mask

        executed = np.array([True, False, True, True, False])
        eps = np.array([0, 0, 0, 1, 1])
        mask = chunk_label_mask(executed, eps)
        np.testing.assert_array_equal(mask[:, :4], [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, True, True],
            [True, True, False, False],
            [True, False, False, False],
        ])

    def test_dagger_relabels_learner_states_and_takes_over(self):
        from unittest.mock import Mock, patch

        import numpy as np
        from rc_engine.tasks import builtin_catalog

        from tools.dagger import MixedExpert

        hold = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
        learner = Mock()
        learner.predict.return_value = [hold] * 4
        expert = MixedExpert("bolt_to_tray", builtin_catalog(), learner, beta=0, max_steps=12)
        try:
            with patch.object(expert.env, "_grab", return_value=np.zeros((54, 96, 3), dtype=np.uint8)):
                expert.run(25000)
            self.assertEqual(len(expert.buf_act), 12)
            self.assertGreater(expert.stats.learner_steps, 0)
            self.assertGreater(expert.stats.recoveries, 0)
            self.assertGreater(expert.stats.expert_steps, 0)
            self.assertLessEqual(expert.buf_expert.index(True), 4)
            self.assertFalse(expert.buf_expert[0])
            self.assertGreater(np.linalg.norm(expert.buf_act[0][:6]), 0.01)
            np.testing.assert_allclose(learner.predict.call_args_list[0][0][0], expert.buf_img[0])
        finally:
            expert.env.close()

    def test_dagger_keeps_learner_chunk_when_it_continues_recovery_motion(self):
        from collections import deque
        from unittest.mock import Mock

        import numpy as np

        from tools.dagger import EpisodeStats, MixedExpert

        expert = MixedExpert.__new__(MixedExpert)
        expert.record = expert.holding = False
        expert.grasp = None
        expert.pending = deque()
        expert.raw = Mock()
        expert.q_tgt = np.zeros(6)
        expert.stats = EpisodeStats()
        expert.recovery_steps = 8
        expert.waypoint = np.array([0.5, 0.0, 0.0])
        position = np.zeros(3)
        expert.reference = position.copy()
        expert.palm = lambda: (position.copy(), np.eye(3))
        expert.fk = lambda _: expert.palm()
        expert.speed, expert.tolerance, expert.drift = 0.3, 0.010, 0.045
        row = [0.015, 0.0, 0.0, 0.0, 0.0, 0.0]

        def advance(values, _):
            position[0] += values[0]

        expert.advance = advance
        for _ in range(8):
            expert.step(row, 1.0, noisy=False)
        self.assertEqual(expert.recovery_steps, 0)
        expert.pending.extend([{"type": "joint_delta", "values": row, "gripper": 1.0}] * 2)
        expert.step(row, 1.0, noisy=False)
        self.assertEqual(expert.recovery_steps, 0)
        self.assertEqual(len(expert.pending), 1)
        np.testing.assert_allclose(expert.reference, position)

    def test_dagger_restarts_pickup_after_learner_drops_the_tray_bolt(self):
        from unittest.mock import Mock, patch

        import numpy as np
        from rc_engine.tasks import builtin_catalog

        from tools.dagger import MixedExpert

        class DropOnFirstCarry(MixedExpert):
            def place(self, name, goal, kind):
                self.beta = 0.0 if self.stats.pickup_attempts == 1 else 1.0
                return super().place(name, goal, kind)

            def pick(self, name, **kwargs):
                self.beta = 1.0
                return super().pick(name, **kwargs)

        learner = Mock()
        learner.predict.return_value = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 4
        expert = DropOnFirstCarry("bolt_to_tray", builtin_catalog(), learner, beta=1.0, max_steps=650)
        try:
            with patch.object(expert.env, "_grab", return_value=np.zeros((54, 96, 3), dtype=np.uint8)):
                expert.run(25000)
            self.assertEqual(expert.stats.drops, 1)
            self.assertEqual(expert.stats.pickup_attempts, 2)
            first_learner = expert.buf_expert.index(False)
            pickup_restart = next(i for i in range(first_learner + 1, len(expert.buf_act))
                                  if expert.buf_act[i][6] == 1.0)
            self.assertLess(pickup_restart - first_learner, 12)
            self.assertTrue(expert.buf_expert[pickup_restart])
        finally:
            expert.env.close()

    def test_camera_planner_uses_goal_order_and_refreshes_wrist_before_contact(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.camera import CameraPlanner, infer_order
        from policy.pose_estimator import PoseEstimate

        def pose(x, y, z, axis=(0.0, 0.0, 1.0)):
            return PoseEstimate(0.99, np.array([x, y, z]), np.array(axis))

        current = {"nut_m36": pose(.72, -.14, -.17), "nut_m24": pose(.73, -.33, -.17)}
        goal = {"nut_m36": pose(.81, -.25, -.10), "nut_m24": pose(.80, -.15, -.10)}
        self.assertEqual(infer_order("Seat the smaller nut before seating the larger nut.", current, goal),
                         ["nut_m24", "nut_m36"])

        name = "washer_m33"
        home, refined = pose(.72, -.23, -.185), pose(.735, -.22, -.185)
        seated = pose(.81, -.30, -.09)
        observations = []
        for step, wrist in enumerate(("home", "above grasp", "above insert")):
            observations.append({"episode_id": "episode", "step": step * 4, "instruction": "Lay the washer over the hole.",
                                 "images": {"wrist": wrist}, "goal": {"wrist": "goal"},
                                 "proprio": {"joint_pos": [-2.93, -1.28, -2.08, -1.37, 1.57, .62], "gripper": 1.0}})
        initial, at_grasp, at_insert = observations
        estimate = Mock(side_effect=[{name: home}, {name: seated}, {name: refined}, {name: home}])
        planner = CameraPlanner(estimate)
        plan = planner._sequence(initial)
        np.testing.assert_allclose(next(plan).position[:2], home.position[:2])
        np.testing.assert_allclose(plan.send(at_grasp).position[:2], refined.position[:2])
        for _ in range(4):
            plan.send(at_grasp)
        self.assertEqual(plan.send(at_insert).grip, 0.0)
        self.assertEqual(estimate.call_args_list[1].kwargs, {"goal": True})
        self.assertEqual([call.args[0]["images"]["wrist"] for call in estimate.call_args_list],
                         ["home", "home", "above grasp", "above insert"])

        estimate.side_effect = [{name: home}, {name: seated}]
        action = planner.act(initial)
        self.assertEqual(planner.act(initial), action)
        self.assertEqual(len(action["actions"]), 4)
        self.assertTrue(all(len(row["values"]) == 6 and np.max(np.abs(row["values"])) <= .05
                            for row in action["actions"]))

    def test_camera_order_preserves_both_public_objects_with_shared_verb(self):
        from numpy import array

        from policy.camera import infer_order
        from policy.pose_estimator import PoseEstimate

        names = ("bolt_m16x50", "bolt_m24x70", "nut_m30")
        current = {name: PoseEstimate(1.0, array([.7, -.22, -.15]), array([0., 0., 1.])) for name in names}
        goal = {name: PoseEstimate(1.0, array([.8, -.17, -.10]), array([0., 0., 1.])) for name in names}
        self.assertEqual(infer_order("Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.",
                                     current, goal), ["bolt_m16x50", "nut_m30"])

    def test_robot_only_kinematics_matches_observed_palm(self):
        import mujoco
        import numpy as np
        from rc_engine.tasks import builtin_catalog

        from policy.skills import flange_jacobian, palm_delta, palm_kinematics

        env = builtin_catalog().make("bolt_to_tray")
        env.render = False
        try:
            obs = env.reset(9000, {"profile": "public"})
            for q in (obs.joint_pos, np.array([-0.8, -1.7, 1.9, -1.7, -1.1, 0.5])):
                env.data.qpos[:6] = q
                mujoco.mj_forward(env.model, env.data)
                pos, rot, jacobian = palm_kinematics(q)
                np.testing.assert_allclose(pos, env._obs().ee_pos, atol=1e-7)
                np.testing.assert_allclose(rot, env.data.site_xmat[env.tip].reshape(3, 3), atol=1e-7)
                self.assertEqual(jacobian.shape, (6, 6))
                flange = np.zeros((3, env.model.nv))
                mujoco.mj_comPos(env.model, env.data)
                mujoco.mj_jacBody(env.model, env.data, flange, None, env.model.body("flange").id)
                np.testing.assert_allclose(flange_jacobian(q), flange[:, :6], atol=1e-7)
                target = pos + [0.003, -0.002, 0.004]
                step = palm_delta(q, target, rot)
                updated = palm_kinematics(q + step)[0]
                self.assertLess(np.linalg.norm(updated - target), np.linalg.norm(pos - target))
                self.assertLessEqual(np.abs(step).max(), 0.05)
        finally:
            env.close()

    def test_arm_box_geometry_matches_safety_box(self):
        import mujoco
        import numpy as np
        from rc_engine.arm_limits import SafetyBox
        from rc_engine.embodiment import HOME_Q
        from rc_engine.tasks import builtin_catalog

        from policy.skills import arm_box_margin, arm_box_path_margin, arm_box_points

        env = builtin_catalog().make("bolt_to_tray")
        box = SafetyBox(env.model)
        try:
            for q in (np.array(HOME_Q), np.array([-2.2, -1.7, -1.8, -1.4, 1.2, 0.5])):
                env.data.qpos[:6] = q
                mujoco.mj_forward(env.model, env.data)
                np.testing.assert_allclose(arm_box_points(q), box.points(env.data), atol=1e-7)
            self.assertGreater(arm_box_margin(HOME_Q), 0.03)
            unsafe = np.array([-3.1951, -2.3251, -1.518, -0.9785, 1.5708, 1.9058])
            self.assertLess(arm_box_path_margin(HOME_Q, unsafe), 0.03)
            unsafe_j3 = np.array(HOME_Q)
            unsafe_j3[2] = np.deg2rad(-159.9)
            self.assertEqual(arm_box_path_margin(HOME_Q, unsafe_j3), -np.inf)
        finally:
            env.close()

    def test_safe_branch_ik_rejects_an_unsafe_solution_path(self):
        from unittest.mock import Mock, patch

        import numpy as np
        from rc_engine.embodiment import HOME_Q

        from policy.skills import arm_box_path_margin, safe_branch_ik

        start = np.array(HOME_Q)
        candidate = np.array([-3.1951, -2.3251, -1.518, -0.9785, 1.5708, 1.9058])
        self.assertLess(arm_box_path_margin(start, candidate), 0.03)
        with patch("policy.skills.branch_ik", return_value=candidate):
            actual = safe_branch_ik(start, np.zeros(3), np.eye(3), Mock(), Mock(), path_start=start)
        np.testing.assert_array_equal(actual, start)

    def test_waypoint_action_preserves_the_checked_arm_box_path(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.skills import arm_box_path_margin, safe_branch_ik, waypoint_action

        joints = np.array([-3.5504534, -2.1262594, -0.8067246, 2.3493911, -0.59218, -1.9623364])
        delta = np.array([-0.1010575, 0.4472511, -0.4383493, -0.3039625, 0.4125211, 0.2624099])
        limit = np.full(6, 0.045)
        safe_margin = arm_box_path_margin(joints, joints + delta)
        self.assertGreater(safe_margin, 0.005)
        self.assertLess(arm_box_path_margin(joints, joints + np.clip(delta, -limit, limit)), 0)

        def ik(q, p, r):
            return safe_branch_ik(q, p, r, Mock(), Mock(), path_start=joints, step_limit=limit)

        with patch("policy.skills.branch_ik", return_value=joints + delta):
            command, _, _ = waypoint_action(ik, joints, np.zeros(3), np.zeros(3), np.eye(3), 0.2, limit)
        np.testing.assert_allclose(command, delta * (0.045 / np.max(np.abs(delta))))
        self.assertGreaterEqual(arm_box_path_margin(joints, joints + command), safe_margin - 1e-9)

    def test_motion_limiter_caps_speed_and_slew_without_consuming_clean_label(self):
        import numpy as np
        from rc_engine.embodiment import HOME_Q

        from policy.skills import MotionLimiter, flange_jacobian

        joints = np.array(HOME_Q)
        jac = flange_jacobian(joints)
        limiter = MotionLimiter()
        previous = np.zeros(6)
        desired = np.full(6, 0.05)
        for delta in (desired, desired, -desired, -desired):
            label = limiter.step(joints, delta, commit=False)
            np.testing.assert_array_equal(limiter.previous, previous)
            actual = limiter.step(joints, delta)
            np.testing.assert_array_equal(actual, label)
            self.assertLessEqual(np.linalg.norm(jac @ actual), 0.22 * 0.05 + 1e-10)
            self.assertLessEqual(np.linalg.norm(jac @ (actual - previous)), 2.0 * 0.05**2 + 1e-10)
            previous = actual

    def test_motion_limiter_slews_from_last_sent_command_after_jacobian_change(self):
        from unittest.mock import patch

        import numpy as np

        from policy.skills import MotionLimiter

        limiter = MotionLimiter()
        joints = np.zeros(6)
        target = np.array([0.05, 0., 0., 0., 0., 0.])
        jacobian = 0.3 * np.eye(3, 6)
        with patch("policy.skills.flange_jacobian", side_effect=[np.zeros((3, 6))] * 3 + [jacobian]):
            for _ in range(3):
                last = limiter.step(joints, target)
            current = limiter.step(joints, -target)
        np.testing.assert_allclose(last, target)
        self.assertLessEqual(np.max(np.abs(current - last)), 0.020 + 1e-10)
        self.assertLessEqual(np.linalg.norm(jacobian @ (current - last)), 2.0 * 0.05**2 + 1e-10)

    def test_motion_limiter_hard_caps_at_changed_pose_without_exceeding_slew(self):
        from unittest.mock import patch

        import numpy as np

        from policy.skills import MotionLimiter

        limiter = MotionLimiter()
        joints = np.zeros(6)
        previous_jacobian = 0.1 * np.eye(3, 6)
        current_jacobian = np.diag([0.29, 0.07, 0.29]) @ np.eye(3, 6)
        with patch("policy.skills.flange_jacobian", side_effect=[previous_jacobian] * 3 + [current_jacobian]):
            for _ in range(3):
                last = limiter.step(joints, [0.05, 0., 0., 0., 0., 0.])
            current = limiter.step(joints + last, [0.05, 0.05, 0., 0., 0., 0.])
        self.assertGreater(np.linalg.norm(current_jacobian @ last), 0.22 * 0.05)
        self.assertLessEqual(np.linalg.norm(current_jacobian @ current), 0.22 * 0.05 + 1e-10)
        self.assertLessEqual(np.linalg.norm(current_jacobian @ (current - last)), 2.0 * 0.05**2 + 1e-10)
        self.assertLessEqual(np.max(np.abs(current - last)), 0.020 + 1e-10)

    def test_servo_guard_scales_each_flange_command_and_limits_tracking_error(self):
        import numpy as np
        from rc_engine.embodiment import HOME_Q

        from policy.skills import MotionLimiter, TRACKING_ANGLE, flange_jacobian

        joints = np.array(HOME_Q)
        delta = np.full(6, 0.05)
        jac = flange_jacobian(joints)
        self.assertGreater(np.linalg.norm(jac @ delta) / 0.05, 0.5)
        motion = MotionLimiter()
        first = motion.guard_chunk(joints, np.zeros(6), 0, [delta] * 4, 0.5)
        self.assertGreater(np.linalg.norm(jac @ first[0]) / 0.05, 0.22)
        self.assertLessEqual(np.linalg.norm(jac @ first[0]) / 0.05, 0.5 + 1e-10)
        np.testing.assert_allclose(motion.targets[2], joints + first[0] + first[1])
        prefix_target = motion.targets[2].copy()
        motion.guard_chunk(joints, np.zeros(6), 2, [delta], 0.5)
        np.testing.assert_array_equal(motion.targets[0], prefix_target)
        for step in range(3, 30):
            [command] = motion.guard_chunk(joints, np.zeros(6), step, [delta], 0.5)
            self.assertLessEqual(np.linalg.norm(jac @ command) / 0.05, 0.5 + 1e-10)
        self.assertTrue(np.all(np.abs(motion.targets[-1] - joints) <= TRACKING_ANGLE + 1e-10))

    def test_servo_guard_blocks_joint_and_box_plane_crossings(self):
        import numpy as np
        from rc_engine.embodiment import HOME_Q

        from policy.skills import MotionLimiter, box_safe

        def guarded_target(q, request):
            [delta] = MotionLimiter().guard_chunk(q, np.zeros(6), 0, [request], 0.5)
            return q + delta

        elbow = np.array(HOME_Q)
        elbow[2] = np.deg2rad(-31.6)
        request = np.array([0, 0, 0.05, 0, 0, 0])
        self.assertFalse(box_safe(elbow + request))
        self.assertLess(guarded_target(elbow, request)[2], np.deg2rad(-30))
        joints = np.array([-2.286, -2.897, -2.356, 1.727, 1.113, -0.548])
        request = np.array([0.05, 0, 0, 0, 0, 0])
        self.assertTrue(box_safe(joints))
        self.assertFalse(box_safe(joints + request))
        self.assertTrue(box_safe(guarded_target(joints, request)))

    def test_expert_ik_keeps_negative_elbow_branch(self):
        import numpy as np

        from policy.skills import branch_ik

        q = np.array([0., 0., -0.1, 0., 0., 0.])
        solved = branch_ik(q, np.array([0., 0., 1.]), np.eye(3),
                           lambda joints: (joints[:3], np.eye(3)), lambda: np.eye(6))
        self.assertLess(solved[2], 0.)
        self.assertGreater(solved[2], q[2])

    def test_safe_expert_ik_uses_requested_candidate_budget(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.skills import branch_ik
        from tools.expert import Expert

        expert = Expert.__new__(Expert)
        expert.motion = Mock()
        q = np.array([0., 0., -0.1, 0., 0., 0.])
        target = np.array([3., 0., -0.1])
        expert.fk = Mock(side_effect=lambda joints: (joints[:3], np.eye(3)))
        expert.jacp, expert.jacr = np.zeros((3, 6)), np.zeros((3, 6))

        def jac_site(_model, _data, jacp, jacr, _tip):
            jacp[:] = np.eye(6)[:3]
            jacr[:] = np.eye(6)[3:]

        expert.m, expert.ikd, expert.tip = Mock(), Mock(), 0
        with patch("mujoco.mj_jacSite", side_effect=jac_site):
            actual = expert.ik(q, target, np.eye(3), iters=35)
        self.assertEqual(expert.fk.call_count, 35)
        short = branch_ik(q, target, np.eye(3), lambda joints: (joints[:3], np.eye(3)), lambda: np.eye(6))
        self.assertGreater(actual[0], short[0])

    def test_calibrated_keypoints_reconstruct_near_contact_labels(self):
        import subprocess
        import sys

        import numpy as np
        import torch

        from policy.camera_geometry import calibrated_rig, side_corrections
        from policy.keypoints import KeypointNet, keypoint_loss, reconstruct
        from tools.train_keypoints import labels
        from tools.train_pose import parts_for

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "keypoints.npz"
            subprocess.run([sys.executable, "-m", "tools.render_poses",
                            "--task", "mock_washer_on_standing_bolt", "--pack", str(PACK),
                            "--first", "9000", "--last", "9000", "--output", str(output), "--keypoints"],
                           env={**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
                                "LP_NUM_THREADS": "2"}, check=True)
            parts = parts_for(output.parent)
            data = labels(output, parts)
            np.testing.assert_array_equal(data["mode"], [0, 1, 2, 3])
            with np.load(output) as archive:
                actual = archive["camera"][0, 1]
            np.testing.assert_allclose(data["corrections"][1], side_corrections(actual))
            corrections = np.insert(data["corrections"][1], 1, 0, axis=0)
            rig = calibrated_rig(data["joints"][1], corrections)
            np.testing.assert_allclose(rig, actual, atol=0.001)
            score, xyz, axis = reconstruct(data["xy"][1], data["visible"][1].astype(float), rig)
            found = score > 0.5
            self.assertTrue(found.any())
            np.testing.assert_allclose(xyz[found], data["xyz"][1, found], atol=0.002)
            np.testing.assert_allclose(axis[found], data["axis"][1, found], atol=0.01)
            model = KeypointNet(len(parts))
            heatmaps, logits, _ = model(torch.from_numpy(data["images"][:1]))
            loss = keypoint_loss(heatmaps, logits, *(torch.from_numpy(data[key][:1])
                                                    for key in ("xy", "visible", "ignore")))
            loss.backward()
            self.assertTrue(loss.isfinite())

    def test_keypoint_confidence_excludes_rejected_wrist(self):
        import numpy as np

        from policy.camera_geometry import calibration, project
        from policy.keypoints import reconstruct

        cameras = np.stack([calibration(position, np.eye(3), 55) for position in
                            ((-0.2, 0., 1.), (0., 0.2, 1.), (0.2, 0., 1.))])
        anchors = np.array([[0., 0., 0.], [-0.02, 0., 0.], [0.02, 0., 0.]])
        pixels = np.stack([project(anchors, camera)[0] for camera in cameras])[:, None]
        pixels[1, :, :, 0] += 0.22
        confidence = np.broadcast_to(np.array([0.4, 0.99, 0.7])[:, None, None], pixels.shape[:-1])
        score, xyz, axis = reconstruct(pixels, confidence, cameras)
        np.testing.assert_allclose(xyz[0], anchors[0], atol=1e-6)
        np.testing.assert_allclose(axis[0], [1., 0., 0.], atol=1e-6)
        self.assertAlmostEqual(score[0], 0.4)

    def test_pose_shard_pairs_goal_and_current_cameras_with_labeled_parts(self):
        import base64
        from io import BytesIO
        import subprocess
        import sys

        import numpy as np
        from PIL import Image
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "poses.npz"
            subprocess.run([sys.executable, "-m", "tools.render_poses",
                            "--task", "mock_washer_on_standing_bolt", "--pack", str(PACK),
                            "--first", "9000", "--last", "9000", "--output", str(output)],
                           env={**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
                                "LP_NUM_THREADS": "2"}, check=True)
            with np.load(output) as shard:
                self.assertEqual(shard["images"].shape, (1, 2, 3, 144, 256, 3))
                self.assertEqual(shard["goal"].shape, (1, 3, 144, 256, 3))
                self.assertEqual(set(shard["kind"][0]), {"bolt", "washer"})
                washer = list(shard["kind"][0]).index("washer")
                bolt = list(shard["kind"][0]).index("bolt")
                self.assertEqual(shard["on"][0, washer], bolt)
                self.assertGreater(np.linalg.norm(shard["goal_pose"][0, washer, :3]
                                                  - shard["pose"][0, washer, :3]), 0.01)
                np.testing.assert_allclose(shard["camera"][0, 0, 0], shard["camera"][0, 1, 0])
                self.assertFalse(np.allclose(shard["camera"][0, 0, 1], shard["camera"][0, 1, 1]))

            from policy.pose_estimator import PoseEstimator
            from policy.pose_net import CAMERAS, PoseNet
            from tools.train_pose import metrics, parts_for, read_split

            root = output.parent
            vocabulary = parts_for(root)
            inputs, unsupported = read_split(root, vocabulary)
            self.assertEqual(tuple(inputs["seen"].shape), (3, 2))
            np.testing.assert_array_equal(inputs["goal"], [False, False, True])
            np.testing.assert_array_equal(inputs["xyz"][0], inputs["xyz"][1])
            model = PoseNet(len(vocabulary))
            report = metrics(model, inputs, vocabulary, unsupported, "cpu")
            self.assertEqual(report["home"]["bolt"]["labels"], 1)
            self.assertEqual(report["goal"]["washer"]["labels"], 1)
            self.assertIsNone(report["home"]["nut"]["median_axis_deg"])
            save_file(model.state_dict(), root / "pose.safetensors")
            (root / "pose.json").write_text(json.dumps({"parts": vocabulary}))
            views = {}
            for cam, rgb in zip(CAMERAS, inputs["images"][0].numpy(), strict=True):
                image = BytesIO()
                Image.fromarray(rgb).save(image, format="JPEG")
                views[cam] = base64.b64encode(image.getvalue()).decode()
            obs = {"images": views, "goal": views, "proprio": {"joint_pos": [0.0] * 6}}
            estimator = PoseEstimator(root, device="cpu")
            for is_goal in (False, True):
                estimated = estimator.estimate(obs, goal=is_goal)
                self.assertEqual(list(estimated), vocabulary)
                for pose in estimated.values():
                    self.assertEqual(pose.position.shape, (3,))
                    self.assertAlmostEqual(float(np.linalg.norm(pose.axis)), 1.0, places=5)

    def test_interrupted_pose_archive_never_replaces_completed_shard(self):
        from unittest.mock import patch

        import numpy as np

        from tools.render_poses import write_archive

        def interrupt(archive, **columns):
            archive.write(b"PK\x03\x04")
            raise OSError("interrupted pose archive")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "poses.npz"
            write_archive(output, {"seed": [9000]})
            with patch("tools.render_poses.np.savez", side_effect=interrupt):
                with self.assertRaisesRegex(OSError, "interrupted pose archive"):
                    write_archive(output, {"seed": [9001]})
            with np.load(output) as shard:
                np.testing.assert_array_equal(shard["seed"], [9000])
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_heldout_clutter_is_ignored_not_counted_as_a_negative(self):
        import subprocess
        import sys

        import numpy as np
        import torch

        from tools.train_pose import metrics, read_split

        class DetectClutter:
            def eval(self):
                pass

            def __call__(self, images, joints, goal):
                return torch.ones((len(images), 2)), torch.zeros((len(images), 2, 3)), torch.zeros((len(images), 2, 3))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "poses.npz"
            subprocess.run([sys.executable, "-m", "tools.render_poses",
                            "--task", "bolt_to_tray", "--first", "9004", "--last", "9004",
                            "--output", str(output)],
                           env={**os.environ, "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
                                "LP_NUM_THREADS": "2"}, check=True)
            with np.load(output) as shard:
                self.assertIn("nut_m24", shard["clutter_id"][0])
                self.assertNotIn("nut_m24", shard["part_id"][0])
            vocabulary = ["bolt_m30x100", "nut_m24"]
            data, unsupported = read_split(root, vocabulary)
            np.testing.assert_array_equal(data["ignore"], [[False, True]] * 3)
            report = metrics(DetectClutter(), data, vocabulary, unsupported, "cpu")
            self.assertEqual(report["home"]["bolt"]["precision"], 1.0)
            self.assertIsNone(report["home"]["nut"]["precision"])

    def test_pi05_tokenizer_replaces_only_with_a_valid_download(self):
        from unittest.mock import patch

        from infra.pi05_artifacts import stage_tokenizer

        def validate(*, model_file):
            if Path(model_file).read_bytes() != b"valid":
                raise RuntimeError("invalid tokenizer")

        with tempfile.TemporaryDirectory() as directory, patch("infra.pi05_artifacts.SentencePieceProcessor", validate):
            path = Path(directory) / "paligemma_tokenizer.model"
            with patch("infra.pi05_artifacts.urlretrieve", side_effect=lambda url, dst: dst.write_bytes(b"partial")):
                with self.assertRaisesRegex(RuntimeError, "invalid tokenizer"):
                    stage_tokenizer(path)
            self.assertFalse(path.exists())
            path.write_bytes(b"old partial")
            with patch("infra.pi05_artifacts.urlretrieve", side_effect=lambda url, dst: dst.write_bytes(b"valid")) as fetch:
                stage_tokenizer(path)
                stage_tokenizer(path)
                fetch.assert_called_once()
            self.assertEqual(path.read_bytes(), b"valid")

    def test_pi05_pilot_archives_keep_square_rgb_and_bounded_actions(self):
        import numpy as np
        from PIL import Image

        from policy.pi05 import action_chunk, encode_actions
        from policy.skills import square_rgb
        from tools.train_pi05 import load_pilot

        sample = Image.fromarray(np.full((126, 224, 3), 123, dtype=np.uint8))
        square = np.asarray(square_rgb(sample, 224))
        self.assertEqual(square.shape, (224, 224, 3))
        self.assertTrue(np.all(square[49:-49] == 123))
        self.assertTrue(np.all(square[:49] == 0))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = np.stack([np.concatenate([square] * 3, axis=-1)] * 2)
            action = np.zeros((2, 7), dtype=np.float32)
            action[0, 0], action[1, 6] = -.05, 1.0
            np.savez(root / "test.npz", imgs=images, acts=action, props=action,
                     eps=[24000, 24001], instr=["move the bolt"] * 2)
            frames, _, actions, _, episodes = load_pilot(root, {"files": ["test.npz"], "frames": 2, "episodes": 2})
            np.testing.assert_array_equal(frames, images)
            np.testing.assert_array_equal(episodes, [0, 1])
            scaled = encode_actions(actions)
            np.testing.assert_array_equal(scaled[:, 6], [-1, 1])
            chunk = action_chunk(scaled)
            self.assertEqual([row["gripper"] for row in chunk["actions"]], [0.0, 1.0])
            self.assertAlmostEqual(chunk["actions"][0]["values"][0], -.05)

    def test_committed_dataset_ignores_unreceipted_shards(self):
        from .collection import committed_dataset

        with tempfile.TemporaryDirectory() as directory:
            demos = Path(directory)
            (demos / "a_21000-21002.json").write_text(json.dumps(dict(task="a", episodes=2, frames=100)))
            (demos / "a_21000-21002_part00.npz").touch()
            (demos / "a_21003-21005_part00.npz").touch()
            (demos / "b_21000-21002.json").write_text(json.dumps(dict(task="b", episodes=0, frames=0)))
            self.assertEqual(committed_dataset(demos), dict(
                episodes=2, frames=100, tasks={"a": 2, "b": 0}, files=["a_21000-21002_part00.npz"]))

    def test_summary_includes_failed_repetitions(self):
        rows = [dict(task="a", score=80.0, success=True), dict(task="a", score=5.0, success=False),
                dict(task="b", score=12.0, success=False)]
        scores = summarize(rows)
        self.assertEqual(scores["a"], {"repetitions": 2, "completion_rate": 0.5, "mean_points": 42.5})
        self.assertEqual(suite_mean(scores, ("a", "b")), 27.25)
        self.assertIsNone(suite_mean(scores, ("a", "b", "c")))

    def test_summary_counts_only_unscored_policy_failures_as_zero(self):
        scores = summarize([
            dict(task="a", score=None, success=False, failure_code="policy_crashed"),
            dict(task="a", score=10.0, success=False, failure_code="policy_timeout"),
            dict(task="b", score=None, success=False, failure_code="infra_error"),
            dict(task="c", score=None, success=True, failure_code=None),
            dict(task="d", score=None, success=False, failure_code="policy_crashed"),
        ])
        self.assertEqual(scores["a"]["mean_points"], 5.0)
        self.assertEqual(scores["d"]["mean_points"], 0.0)
        self.assertEqual(suite_mean(scores, ("a", "d")), 2.5)
        self.assertIsNone(suite_mean(scores, ("a", "b")))
        self.assertIsNone(suite_mean(scores, ("a", "c")))

    def test_local_policy_scratch_relocates_caches_not_selected_inputs(self):
        from unittest.mock import patch

        from infra.eval import policy_env

        repo, weights = Path("/scratch/submission"), Path("/scratch/checkpoint")
        scratch = Path("/scratch/audit/scratch")
        with patch.object(Path, "mkdir"):
            env = policy_env(repo, weights, scratch)
        self.assertEqual(env["RC_SUBMISSION_DIR"], str(repo.resolve()))
        self.assertEqual(env["RC_WEIGHTS_DIR"], str(weights.resolve()))
        self.assertEqual(env["HOME"], str(scratch.resolve() / "home"))
        self.assertEqual(env["HF_HUB_CACHE"], str(scratch.resolve() / "hf/hub"))
        self.assertEqual(env["RC_SCRATCH"], str(scratch.resolve()))

    def test_pending_policy_is_stopped_before_next_repetition(self):
        from unittest.mock import Mock, patch

        from rc_runner.episode import EpisodeResult

        from .eval import evaluate

        task = PUBLIC[0]
        mock_engine = Mock()
        mock_engine.readyz.return_value = {"scorer": "engine-v2"}
        mock_engine.tasks.return_value = (3, [{"task_id": task}])
        pending = EpisodeResult(1, task, 9000, score=2.5, policy_pending=True)
        next_rep = EpisodeResult(2, task, 9001, score=0.0)
        processes = [Mock(pid=1000), Mock(pid=1001)]
        policies = [Mock(), Mock()]
        events = Mock()
        events.Popen.side_effect = processes
        events.run_episode.side_effect = [pending, next_rep]
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            "infra.eval", EngineClient=Mock(return_value=mock_engine), wait_for_engine=Mock(),
            PolicyClient=Mock(side_effect=policies), startup_and_warmup=Mock(side_effect=lambda *a, **k: {}),
            run_episode=events.run_episode, stop=events.stop, policy_env=Mock(), process_peak_rss=Mock(return_value=None)
        ), patch("infra.eval.subprocess.Popen", events.Popen):
            path = Path(directory)
            result = evaluate("unused", path, path, [task], [9000, 9001], path)
        self.assertEqual([call[0] for call in events.mock_calls],
                         ["Popen", "run_episode", "stop", "Popen", "run_episode", "stop"])
        self.assertEqual([call.kwargs["policy"] for call in events.run_episode.call_args_list], policies)
        self.assertEqual([row["score"] for row in result["episodes"]], [2.5, 0.0])

    def test_expert_stops_when_engine_ends_unsuccessfully(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import numpy as np

        from tools.expert import EpisodeDone, Expert

        expert = Expert.__new__(Expert)
        expert.raw, expert.steps, expert.record, expert.max_steps = None, 0, False, 1200
        expert.env = Mock()
        expert.env.step.return_value = SimpleNamespace(obs=None, score=2.5, done=True, success=False, limits={})
        with self.assertRaises(EpisodeDone):
            expert.step(np.zeros(6), 1.0, noisy=False)
        self.assertEqual((expert.steps, expert.score, expert.success), (1, 2.5, False))
        expert.env.step.assert_called_once()

    def test_expert_noise_requires_transit_and_non_hold(self):
        from unittest.mock import Mock

        import numpy as np

        from tools.expert import Expert

        expert = Expert.__new__(Expert)
        expert.debug = False
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert.q_tgt, expert.setp = np.zeros(6), np.zeros(3)
        expert.ik = Mock(return_value=np.zeros(6))
        expert.step = Mock()
        expert.go([0, 0], 0, np.eye(3), 1.0, max_steps=1, transit=True)
        expert.go([0, 0], 0, np.eye(3), 1.0, max_steps=1)
        expert.go([0, 0], 0, np.eye(3), 1.0, hold=1, transit=True)
        self.assertEqual([call.kwargs["noisy"] for call in expert.step.call_args_list], [True, False, False])


    def test_expert_audit_trace_keeps_terminal_submitted_action_and_target_distinct(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import numpy as np

        from tools.expert import EpisodeDone, Expert

        def obs(q):
            return SimpleNamespace(joint_pos=np.full(6, q), joint_vel=np.zeros(6), gripper=0.8,
                                   ee_pos=np.zeros(3), ee_quat=[1, 0, 0, 0])

        expert = Expert.__new__(Expert)
        expert.record, expert.audit_trace = False, True
        expert.raw, expert.steps, expert.max_steps = obs(0.10), 0, 1200
        expert.q_tgt, expert.trace = np.full(6, 0.20), []
        expert.noise = 0.10
        expert.rng = Mock()
        expert.rng.normal.return_value = np.full(6, 0.3)
        expert.env = Mock(target=np.full(6, 0.225))
        expert.env.state_hash.return_value = "terminal-hash"
        expert.env.step.return_value = SimpleNamespace(
            obs=obs(0.11), score=0.0, done=True, success=False, limits={"protective_stop": {"step": 1}},
        )
        with self.assertRaises(EpisodeDone):
            expert.step(np.full(6, 0.04), 0.0, noisy=True)
        row, = expert.trace
        sent, = expert.env.step.call_args.args
        np.testing.assert_array_equal(row["submitted_actions"], [*sent.values, sent.gripper])
        np.testing.assert_allclose(row["submitted_actions"], [0.05] * 6 + [0.0])
        np.testing.assert_allclose(row["acts"], [0.04] * 6 + [0.0])
        np.testing.assert_allclose(row["target_before"], 0.20)
        np.testing.assert_allclose(row["applied_target_delta"], 0.025)
        np.testing.assert_allclose(row["measured_joint_delta"], 0.01)
        self.assertTrue(row["protective_stop"])
        self.assertEqual(row["state_hash"], "terminal-hash")
        self.assertEqual(expert.end_reason, "protective_stop")

    def test_oracle_uses_recorded_action_in_bc_adapter(self):
        import base64
        import io

        import numpy as np
        from PIL import Image

        from tools.audit.oracle_replay import CAMS, RecordedBCPolicy, action

        jpeg = io.BytesIO()
        Image.new("RGB", (16, 9)).save(jpeg, format="JPEG")
        images = {cam: base64.b64encode(jpeg.getvalue()).decode() for cam in CAMS}
        policy = RecordedBCPolicy()
        policy.uses_goal = False
        policy.actions = np.array([[0.0] * 6 + [1.0], [0.01] * 6 + [0.0]])
        for step in (0, 1, 0):
            self.assertEqual(policy.act({"images": images, "step": step}),
                             {"type": "action_chunk", "actions": [action(policy.actions[step])]})

    def test_expert_frames_match_contract_jpeg_preprocessing(self):
        import numpy as np
        from rc_engine.schema import GOAL_HEIGHT, GOAL_WIDTH, encode_policy_images

        from tools.audit.oracle_replay import CAMS, pixels
        from tools.expert import Expert

        frames = {cam: np.random.default_rng(i).integers(0, 256, (GOAL_HEIGHT, GOAL_WIDTH, 3), dtype=np.uint8)
                  for i, cam in enumerate(CAMS)}
        expert = Expert.__new__(Expert)
        expert.square_frames = 0
        expert.audit_trace = True
        np.testing.assert_array_equal(expert.frames(frames), pixels({"images": encode_policy_images(frames, 90)}))

    @unittest.skipUnless(os.environ.get("RC_TEST_ORACLE_TRACE") and os.environ.get("RC_TEST_ENGINE"),
                         "requires a successful rendered trace and a matching engine")
    def test_oracle_replays_success_through_shared_evaluator(self):
        from tools.audit.oracle_replay import replay

        with tempfile.TemporaryDirectory() as tmp:
            row = replay(os.environ["RC_TEST_ENGINE"], Path(os.environ["RC_TEST_ORACLE_TRACE"]),
                         Path(tmp), sdk=os.environ.get("RC_TEST_ORACLE_SDK") == "1",
                         policy_port=int(os.environ.get("RC_TEST_ORACLE_PORT", "8080")))
        self.assertTrue(row["success"])

    def test_phase_metrics_distinguish_grasp_pickup_and_stop(self):
        from tools.audit.phase_eval import PhaseTrace

        def state(z, two_pads=False, closed=False, met=False):
            return {"ee": [0, 0, z + 0.04], "closed": closed, "goals_met": int(met), "parts": {
                "part": {"pos": [0, 0, z], "two_pads": two_pads, "met": met, "pose_ok": met,
                         "distance": 0.0 if met else 0.2},
            }}

        trace = PhaseTrace(state(0.01))
        trace.observe(state(0.01, two_pads=True, closed=True), {})
        self.assertTrue(trace.report()["grasp"])
        self.assertFalse(trace.report()["pickup"])
        trace.observe(state(0.05, two_pads=True, closed=True), {})
        self.assertTrue(trace.report()["pickup"])
        stop = {"limit": "plane:left", "step": 3}
        trace.observe(state(0.02, met=True), {"protective_stop": stop})
        row = trace.report()
        self.assertAlmostEqual(row["max_lift_m"], 0.04)
        self.assertEqual(row["protective_stop"], stop)
        self.assertEqual(row["phase_steps"]["placement"], 1)

    def test_visual_ablation_only_replaces_requested_view_triplet(self):
        import base64
        import io

        from PIL import Image

        from tools.audit.visual_ablation import Ablation

        with tempfile.TemporaryDirectory() as tmp:
            bank = Path(tmp)
            for task, seed in (("a", 9000), ("a", 9001), ("b", 9000)):
                directory = bank / task / str(seed)
                directory.mkdir(parents=True)
                for step in (0, 4):
                    marker = f"{task}/{seed}/{step}"
                    (directory / f"{step}.json").write_text(json.dumps({"images": marker, "goal": marker}))
            obs = {"images": "a/9000/0", "goal": "a/9000/0", "proprio": {"joint_pos": [0.0] * 6}}
            for mode, field, replacement in (("temporal_shuffle", "images", "a/9000/4"),
                                             ("episode_shuffle", "images", "a/9001/0"),
                                             ("wrong_goal", "goal", "b/9000/0")):
                self.assertEqual(Ablation(bank, mode).observation(obs, "a", 9000, 0),
                                 {**obs, field: replacement})
            jpeg = io.BytesIO()
            Image.new("RGB", (16, 9), (255, 255, 255)).save(jpeg, format="JPEG")
            obs["images"] = {"wrist": base64.b64encode(jpeg.getvalue()).decode()}
            black = Ablation(bank, "black").observation(obs, "a", 9000, 0)
            self.assertEqual(black["goal"], obs["goal"])
            self.assertEqual(black["proprio"], obs["proprio"])
            image = Image.open(io.BytesIO(base64.b64decode(black["images"]["wrist"])))
            self.assertEqual(image.size, (16, 9))
            self.assertEqual(image.getextrema(), ((0, 0), (0, 0), (0, 0)))

    def test_expert_records_clean_command_before_advancing_with_noise(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        expert.box_preview, expert.record, expert.noise = True, False, 0.03
        expert.raw, expert.steps = object(), 12
        expert.rng = Mock()
        expert.rng.normal.return_value = np.full(6, 0.03)
        clean, executed = np.full(6, 0.002), np.full(6, 0.003)
        expert.safe_step = Mock(side_effect=[(clean, None), (executed, None)])
        expert.advance = Mock()
        expert.recorder = Mock()

        def capture(current, delta, grip):
            expert.advance.assert_not_called()
            self.assertEqual((current.steps, grip), (12, 1.0))
            np.testing.assert_array_equal(delta, clean)

        expert.recorder.capture.side_effect = capture
        expert.step(np.zeros(6), 1.0, noisy=True)
        expert.recorder.capture.assert_called_once()
        np.testing.assert_array_equal(expert.advance.call_args.args[0], executed)

    def test_expert_labels_vertical_placement_descent(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import numpy as np

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        expert.env = Mock()
        expert.env.seated_pose.return_value = np.zeros(3), np.eye(3)
        expert.env.part_pose.return_value = np.zeros(3), np.eye(3)
        expert.env._tray_slots.return_value = {}
        expert.env.task.part.return_value.part.length = 0.05
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert.go = Mock()
        expert.align_bolt = expert.approach_washer_bore = expert.orient_for_descent = Mock()
        expert.release = Mock()
        goal = SimpleNamespace(on=None, pose="standing")

        expert.place_washer("washer", goal)
        self.assertEqual(expert.go.call_args_list[1].kwargs["label"].split()[0], "lower")
        expert.go.reset_mock()
        expert.place_vertical_bolt("bolt", goal)
        self.assertEqual(expert.go.call_args.kwargs["label"].split()[0], "lower")
        expert.go.reset_mock()
        goal.on, goal.pose = "washer", None
        expert.place_vertical_bolt("bolt", goal)
        self.assertEqual([call.kwargs["label"].split()[0] for call in expert.go.call_args_list[-2:]],
                         ["insert", "insert"])

    def test_expert_retries_a_missed_washer_pickup(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, call

        import numpy as np

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        expert.env = Mock()
        expert.env._parts = {"washer": SimpleNamespace(part=SimpleNamespace(shape="washer"))}
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert._grasp_part = Mock(return_value=True)
        expert.go = Mock()
        for height, picked in ((0.10, True), (0.01, False)):
            with self.subTest(picked=picked):
                expert.env.part_pose.side_effect = [(np.array([0, 0, z]), np.eye(3))
                                                   for z in (0.0, 0.0, 0.0, height)]
                expert._grasp_part.reset_mock()
                expert.go.reset_mock()
                self.assertIs(expert.pick("washer"), picked)
                self.assertEqual(expert._grasp_part.call_args_list, [call("washer", 0.0), call("washer", 0.0)])
                expert.go.assert_called_once()
                self.assertEqual(expert.go.call_args.kwargs["label"], "reopen")

    def test_expert_washer_retry_keeps_descend_and_close_above_table(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import numpy as np

        from policy.skills import EXPERT_TABLE_Z, Expert

        expert = Expert.__new__(Expert)
        expert.env = Mock()
        expert.env._parts = {"washer": SimpleNamespace(part=SimpleNamespace(shape="washer"))}
        expert.env.part_pose.return_value = np.zeros(3), np.eye(3)
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert.pad_tip = 0.15
        expert.go = Mock()

        self.assertFalse(expert.pick("washer"))
        grasp_heights = [call.args[1] for call in expert.go.call_args_list
                         if call.kwargs["label"] in ("descend", "close")]
        self.assertEqual(len(grasp_heights), 4)
        np.testing.assert_allclose(grasp_heights, EXPERT_TABLE_Z + expert.pad_tip + 0.001)

    def test_expert_eval_uses_default_safety_without_an_opt_in_flag(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest.mock import Mock, patch

        from . import expert_eval

        env = Mock()
        expert_type = expert_eval.Expert
        expert = expert_type("bolt_to_tray", 0, env=env)
        self.assertTrue(expert.safe_path_ik)
        with patch("sys.argv", ["expert_eval", "--help"]), redirect_stdout(StringIO()) as output:
            with self.assertRaises(SystemExit) as error:
                expert_eval.main()
        self.assertEqual(error.exception.code, 0)
        self.assertNotIn("--a4979fc-guard", output.getvalue())

        expert.success, expert.score, expert.steps, expert.protective_stop = True, 42.0, 100, None
        expert.run = Mock()
        catalog = Mock()
        with patch("sys.argv", ["expert_eval", "--seeds", "0-0"]), patch.multiple(
            expert_eval, Expert=Mock(return_value=expert), PUBLIC=("bolt_to_tray",),
            MOCK=("mock",), builtin_catalog=Mock(return_value=catalog), load_packs=Mock(),
        ), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            expert_eval.main()
            expert_eval.Expert.assert_any_call("bolt_to_tray", noise=0, record=False, debug=False,
                                               catalog=catalog, max_steps=1200, headless=True)

    def test_expert_inserts_m24_bolt_with_decoys(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_m24_hole_decoy", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9001), "success")
            self.assertIsNone(expert.protective_stop)
        finally:
            expert.env.close()

    def test_expert_chooses_an_approach_for_a_washer_bore(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_bolt_on_washer", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9000), "success")
            self.assertIsNone(expert.protective_stop)
        finally:
            expert.env.close()

    def test_expert_replaces_a_rejected_washer_bore_waypoint(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        start, target, above = np.zeros(3), np.array([0.01, 0, 0]), np.array([0.02, 0, 0])
        frame = np.eye(3)
        expert.env = Mock()
        expert.env.part_pose.return_value = start, frame
        expert.palm = Mock(return_value=(start, frame))
        expert.m = SimpleNamespace(jnt_range=np.tile([-2, 2], (6, 1)))
        expert.q_tgt = np.zeros(6)
        expert.ikd = SimpleNamespace(qpos=expert.q_tgt)
        expert.forearm_wrist_geoms = Mock(return_value=(0, 1))
        expert.go = Mock()

        def ik(q, p, r, *, iters):
            return np.r_[p, 0.0, 0.0, 0.0]

        def fk(q):
            expert.ikd.qpos = q
            return q[:3], frame

        expert.ik, expert.fk = ik, fk
        with patch("mujoco.mj_geomDistance", side_effect=lambda m, d, a, b, limit, out:
                   0.0 if np.isclose(d.qpos[0], above[0]) else limit):
            expert.approach_washer_bore("bolt", target, above)

        self.assertEqual(expert.go.call_count, 2)
        for call in expert.go.call_args_list:
            np.testing.assert_array_equal(np.r_[call.args[0], call.args[1]], start)


    def test_expert_threads_bolt_through_washer(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_bolt_on_washer", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9001), "success")
        finally:
            expert.env.close()

    def test_expert_recovers_nut_on_edge(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_m36_then_m24", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9000), "success")
        finally:
            expert.env.close()

    def test_expert_seats_short_bolt_and_nut(self):
        from tools.expert import Expert

        expert = Expert("bolt_and_nut_to_fixture", 0, False, False, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9000), "success")
        finally:
            expert.env.close()

    def test_expert_lifts_and_stands_small_lying_bolt(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert
        from .training_pack import write_pack

        catalog = builtin_catalog()
        with tempfile.TemporaryDirectory() as directory:
            load_packs(write_pack(Path(directory)), catalog)
        expert = Expert("train_stand_0", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(20001), "success")
        finally:
            expert.env.close()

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
            filtered = load(paths, {"demo0": [100], "demo1": [101]}, uses_goal=True)
            self.assertEqual(filtered["eps"].tolist(), [0, 1, 1])
            self.assertEqual(filtered["goals"][filtered["eps"]].ravel().tolist(), [1, 10, 10])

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

    def test_recorder_v2_idle_gaps_bound_training_chunks_without_splitting_episode(self):
        import numpy as np

        from tools.recorder_v2 import IdleGate
        from tools.train_bc import chunk_targets, contiguous_chunk_mask, load

        gate = IdleGate()
        rows = [gate.step([0.0] * 6, 0.0, "close", holding=True) for _ in range(9)]
        self.assertEqual(rows, [(False, True)] + [(True, True)] * 5 + [(True, False)] * 3)
        self.assertEqual(json.dumps({"raw_idle": sum(idle for idle, _ in rows)}), '{"raw_idle": 8}')
        self.assertEqual(gate.step([0.0] * 6, 1.0, "release", holding=True), (False, True))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.npz"
            np.savez(path, imgs=np.zeros((3, 144, 256, 9), np.uint8), props=np.zeros((3, 7)),
                     acts=np.full((3, 7), 0.05), eps=np.full(3, 60000), instr=np.full(3, "Seat the nut."),
                     step=[3, 4, 10], chunk_start=[True, False, True])
            data = load([path])
        self.assertEqual(data["imgs"].shape, (3, 54, 96, 9))
        np.testing.assert_array_equal(data["eps"], [0, 0, 0])
        segments = np.cumsum(data["chunk_start"])
        np.testing.assert_array_equal(chunk_targets(data["acts"], segments)[:2, :3, 0], [[1, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(contiguous_chunk_mask(segments)[:, :3],
                                      [[True, True, False], [True, False, False], [True, False, False]])

    def test_recorder_v2_keeps_small_transit_commands(self):
        from tools.recorder_v2 import IDLE_RAD, IdleGate

        gate = IdleGate()
        delta = [IDLE_RAD / 2] * 6
        rows = [gate.step(delta, 0.0, "carry", holding=False) for _ in range(12)]
        self.assertEqual(rows, [(False, True)] + [(True, True)] * 11)
        holds = [gate.step(delta, 0.0, "carry", holding=True) for _ in range(6)]
        self.assertEqual(holds, [(True, True)] * 5 + [(True, False)])
        self.assertEqual(gate.step(delta, 0.0, "carry", holding=False), (True, True))

    def test_recorder_v2_probe_renders_saved_physics_not_live_state(self):
        from unittest.mock import patch

        import mujoco
        import numpy as np
        from rc_engine.tasks import builtin_catalog

        from tools.recorder_v2 import frames, render_state

        env = builtin_catalog().make("bolt_to_tray")
        try:
            model, data = env.model, env.data
            env._refresh_scene_kinematics()
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            saved = np.empty(mujoco.mj_stateSize(model, spec))
            mujoco.mj_getState(model, data, saved, spec)
            camera = model.camera("wrist").id

            def sample_pose(render_data, _camera, size):
                return np.broadcast_to(render_data.cam_xpos[camera], (*size[::-1], 3)).copy()

            with patch.object(env, "_grab", side_effect=sample_pose):
                expected = frames(env)
                data.qpos[0] += 0.2
                env._refresh_scene_kinematics()
                self.assertFalse(np.array_equal(frames(env), expected))
                np.testing.assert_array_equal(render_state(env, saved), expected)
        finally:
            env.close()

    def test_recorder_v2_official_instruction_pool_contains_no_metric_skus(self):
        from .training_pack import pack

        tasks = pack(official_instructions=True)["tasks"]
        self.assertEqual(len(tasks), 18)
        for task in tasks:
            for instruction in task["instructions"]:
                self.assertNotRegex(instruction, r"\b[Mm]\d")
                self.assertEqual("then" in instruction, task["ordered"])

    def test_recorder_v2_only_reads_shards_listed_by_matching_receipts(self):
        import numpy as np
        from rc_engine.cell import BASE_Z

        from .recording_schema import archive_paths
        from tools.train_pose import parts_for, read_split

        task = "train_stand_0"
        path = f"shards/{task}/60000.npz"
        provenance = dict(engine_commit="engine", expert_commit="expert", policy_image="image", render_backend="egl")
        row = dict(task=task, kept=1, files=[path], seed_range=[60000, 60002], **provenance)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / path).parent.mkdir(parents=True)
            (root / path).touch()
            (root / path).with_name("60001.npz").touch()
            receipt = root / "receipts" / f"{task}.json"
            receipt.parent.mkdir()
            receipt.write_text(json.dumps(row))
            (root / "dataset.json").write_text(json.dumps(dict(schema_version=2, tasks=[row], **provenance)))
            self.assertEqual(archive_paths(root), [root / path])
            images = np.zeros((2, 144, 256, 9), dtype=np.uint8)
            images[..., :3], images[..., 3:6], images[..., 6:] = 1, 2, 3
            np.savez(root / path, imgs=images, props=np.zeros((2, 7), dtype=np.float32), step=[0, 8],
                     part_id=[["nut_m24", "bolt_m24x80"]] * 2, part_clutter=[[False, True]] * 2,
                     part_pose=np.broadcast_to([0.1, 0.2, BASE_Z + 0.3, 1, 0, 0, 0], (2, 2, 7)))
            self.assertEqual(parts_for(root), ["nut_m24"])
            data, _ = read_split(root, ["nut_m24", "bolt_m24x80"])
            np.testing.assert_array_equal(data["images"][:, :, 0, 0, 0], [[2, 1, 3]] * 2)
            np.testing.assert_allclose(data["xyz"][:, 0], [[0.1, 0.2, 0.3]] * 2)
            np.testing.assert_array_equal(data["axis"][:, 0], [[0, 0, 1]] * 2)
            np.testing.assert_array_equal(data["seen"], [[True, False]] * 2)
            np.testing.assert_array_equal(data["ignore"], [[False, True]] * 2)
            np.testing.assert_array_equal(data["mode"], [0, 1])
            self.assertFalse(data["goal"].any())
            receipt.write_text(json.dumps({**row, "engine_commit": "different"}))
            with self.assertRaisesRegex(ValueError, "does not match the collection card"):
                archive_paths(root)

    def test_current_only_pose_checkpoint_cannot_drive_camera_policy(self):
        from unittest.mock import patch

        import torch

        from policy.camera import CameraPolicy
        from policy.pose_estimator import PoseEstimator
        from tools import train_pose

        data = dict(images=torch.zeros((1, 3, 32, 32, 3), dtype=torch.uint8), joints=torch.zeros(1, 6),
                    goal=torch.tensor([False]), mode=torch.tensor([0]), xyz=torch.zeros(1, 1, 3),
                    axis=torch.tensor([[[0., 0., 1.]]]), seen=torch.tensor([[True]]),
                    ignore=torch.tensor([[False]]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "weights"
            argv = ["train_pose", "--train", str(root / "train"), "--heldout", str(root / "heldout"),
                    "--out", str(out), "--steps", "1", "--batch", "1"]
            with (patch("sys.argv", argv), patch.object(train_pose, "parts_for", return_value=["nut_m24"]),
                  patch.object(train_pose, "read_split", return_value=(data, {})),
                  patch.object(train_pose, "metrics", return_value={})):
                train_pose.main()
            self.assertIs(json.loads((out / "pose.json").read_text())["supports_goal"], False)
            estimator = PoseEstimator(out, device="cpu")
            with self.assertRaisesRegex(ValueError, "not trained on goal views"):
                estimator.estimate({}, goal=True)
            with patch.dict(os.environ, {"RC_WEIGHTS_DIR": str(out)}):
                with self.assertRaisesRegex(ValueError, "requires a pose checkpoint trained on goal views"):
                    CameraPolicy().load()

    def test_keypoint_checkpoint_goal_support_uses_training_counts(self):
        from unittest.mock import patch

        from safetensors.torch import save_file

        from policy.camera import CameraPolicy
        from policy.keypoints import KeypointNet
        from policy.pose_estimator import PoseEstimator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(KeypointNet(1).state_dict(), root / "pose.safetensors")
            with patch.dict(os.environ, {"RC_WEIGHTS_DIR": directory}):
                for count in (0, 2):
                    with self.subTest(goal_samples=count):
                        (root / "pose.json").write_text(json.dumps({
                            "method": "keypoints-v2", "parts": ["nut_m24"], "train_samples": {"goal": count},
                            "heldout_samples": {"goal": 2},
                        }))
                        estimator = PoseEstimator(root, device="cpu")
                        self.assertIs(estimator.supports_goal, count > 0)
                        if count:
                            CameraPolicy().load()
                        else:
                            with self.assertRaisesRegex(ValueError, "not trained on goal views"):
                                estimator.estimate({}, goal=True)
                            with self.assertRaisesRegex(ValueError, "requires a pose checkpoint trained on goal views"):
                                CameraPolicy().load()

    def test_one_cycle_accepts_short_training_runs(self):
        import math
        import torch

        from tools.train_bc import schedule

        for steps in (1, 2, 3, 20, 40):
            with self.subTest(steps=steps):
                opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
                scheduler = schedule(opt, steps)
                for _ in range(steps):
                    opt.step()
                    scheduler.step()
                    self.assertTrue(math.isfinite(scheduler.get_last_lr()[0]))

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
