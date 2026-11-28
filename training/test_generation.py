import unittest
from unittest.mock import patch

import numpy as np
from rc_engine.arm_limits import BOX_BODIES, STOP_SPEED
from rc_engine.embodiment import HOME_Q
from rc_engine.schema import JointDelta
from rc_engine.tasks.tabletop import GOAL_ARM_Q

from policy.skills import Expert, arm_box_path_margin, arm_box_points
from tools.generate_demos import (
    DISTRACTORS, FEATURES, PROFILE, TASKS, packed_shards, pick_variants, shard_arguments, variant_quotas,
)
from tools.recorder_v2 import IdleGate, Recorder
from tools.train_augment import augment_rgb, measured_delta
from tools.training_sim import TrainingEnv, load_profile, load_tasks


class TrainingGenerationTest(unittest.TestCase):
    def test_pack_and_wide_profile(self):
        tasks = load_tasks(TASKS)
        self.assertEqual(set(pick_variants("all")), set(tasks))
        self.assertEqual(len(tasks), 23)
        profile = load_profile(PROFILE)
        self.assertEqual(profile.fixture_xy_m, 0.08)
        self.assertEqual(profile.camera_pos_m, 0.03)
        self.assertEqual(profile.clutter_max, 4)
        self.assertEqual(len(profile.rooms), 4)
        task = tasks["train_nut_bolt_then_tray"]
        self.assertEqual(GOAL_ARM_Q, HOME_Q)
        self.assertTrue(task.ordered)
        self.assertEqual([g.seat for g in task.goals], ["hex_m30", "bore_m16", "tray"])
        env = TrainingEnv(task, profile)
        env.render = False
        try:
            env.reset(101)
            self.assertIn(env.episode.room, profile.rooms)
            self.assertEqual(set(env.episode.camera_offset), {"left", "right"})
        finally:
            env.close()

    def test_training_transform_and_joint_labels(self):
        self.assertEqual(FEATURES["observation.images.wrist"]["shape"], (360, 640, 3))
        original = np.full((16, 32, 3), 127, dtype=np.uint8)
        modified = augment_rgb(original, np.random.default_rng(11))
        self.assertEqual(modified.shape, original.shape)
        self.assertEqual(modified.dtype, original.dtype)
        self.assertTrue(np.all(original == 127))
        labels = measured_delta([[1.25] * 6 + [1]], [[1] * 6 + [0.2]])
        np.testing.assert_array_equal(labels, [[0.25] * 6 + [1]])

    def test_reachability_rejects_wrist_2_exit_between_safe_endpoints(self):
        env = TrainingEnv(load_tasks(TASKS)["train_m33w_bore_m16"], None)
        env.render = False
        try:
            env.reset(100)
            home = env.data.site_xpos[env.tip].copy()
            target = home + [0.06, 0, 0]
            self.assertTrue(env._reachable(target))
            endpoint = env._reach_data.qpos[:6].copy()
            direction = endpoint - HOME_Q
            points = env._box.points

            def wrist_exit(data):
                sample = points(data).copy()
                fraction = np.dot(data.qpos[:6] - HOME_Q, direction) / np.dot(direction, direction)
                if 0.1 < fraction < 0.9:
                    sample[BOX_BODIES.index("wrist_2_link"), 1] = 0.46
                return sample

            with patch.object(env._box, "points", side_effect=wrist_exit):
                self.assertFalse(env._reachable(target))
        finally:
            env.close()

    def test_extra_distractors_do_not_replace_kit_parts(self):
        stock = load_tasks(TASKS)
        extra = load_tasks(TASKS, DISTRACTORS)
        cases = ("train_m33w_tray", "train_m24n_hex_m24")
        self.assertEqual(len({tp.part.part_id for name in cases for tp in extra[name].clutter
                              if tp.part.part_id.startswith("distractor_")}), 12)
        for name in cases:
            self.assertEqual(extra[name].parts, stock[name].parts)
            env = TrainingEnv(extra[name], load_profile(PROFILE))
            env.render = False
            try:
                env.reset(101)
                self.assertLessEqual(len(env.active_clutter), 4)
                self.assertTrue(any(env._parts[n].part.part_id.startswith("distractor_") for n in env.active_clutter))
            finally:
                env.close()

    def test_clean_label_matches_the_actual_servo_step(self):
        name = "train_m33w_bore_m16"
        env = TrainingEnv(load_tasks(TASKS)[name], None)
        env.render = False
        try:
            expert = Expert(name, 0.05, record=lambda *args: None, env=env)
            env.reset(100)
            expert.bind_model()
            delta = np.array([0.04, 0.01, 0.01, 0.01, 0, 0])
            with patch.object(env._speed, "scale_step", return_value=(0.5, False, False)):
                clean = expert.clean_next_joints(delta, 0.25)
                real = env.step(JointDelta(tuple(delta), 0.25)).obs.joint_pos
            np.testing.assert_allclose(clean, real, atol=1e-9, rtol=0)
        finally:
            env.close()

    def test_safety_preview_limits_noisy_executed_flange_speed(self):
        name = "train_m33w_bore_m16"
        env = TrainingEnv(load_tasks(TASKS)[name], None)
        env.render = False
        try:
            env.reset(100)
            expert = Expert(name, 0.05, env=env)
            expert.bind_model()
            delta = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0])
            self.assertIsNone(expert.preview_step(delta, 1.0, STOP_SPEED, 0.0))
            safe, prediction = expert.safe_step(delta, 1.0)
            step = env.step(JointDelta(tuple(safe), 1.0))
            self.assertNotIn("protective_stop", step.limits)
            np.testing.assert_allclose(prediction, step.obs.joint_pos, atol=1e-9, rtol=0)
        finally:
            env.close()

    def test_pinned_ik_box_geometry_and_joint_range(self):
        env = TrainingEnv(load_tasks(TASKS)["train_m33w_bore_m16"], None)
        env.render = False
        try:
            env.reset(100)
            np.testing.assert_allclose(arm_box_points(env.data.qpos[:6]), env._box.points(env.data), atol=1e-8, rtol=0)
            self.assertGreater(arm_box_path_margin(HOME_Q, HOME_Q), 0)
            invalid = np.asarray(HOME_Q).copy()
            invalid[2] = 0
            self.assertEqual(arm_box_path_margin(HOME_Q, invalid), -np.inf)
        finally:
            env.close()

    def test_training_keeps_force_in_measure_mode_and_box_always_on(self):
        task = load_tasks(TASKS)["train_m33w_bore_m16"]
        with patch("rc_engine.tasks.tabletop.safety_stop_mode", return_value="enforce"):
            env = TrainingEnv(task, None)
        env.render = False
        try:
            env.reset(100)
            self.assertFalse(env.enforce_safety_stop)
            with patch.object(env._box, "check", return_value=("speed:tcp", 0.61)):
                res = env.step(JointDelta((0.0,) * 6, 1.0))
            self.assertTrue(res.done)
            self.assertFalse(res.success)
            self.assertEqual(res.limits["protective_stop"]["limit"], "speed:tcp")
        finally:
            env.close()

    def test_success_quota_is_shared_over_the_full_seed_range_for_each_variant(self):
        variants = pick_variants("all")
        actual = shard_arguments("baseline", variants, 10000, 10400, 5, 25, 44, 0.05, False)
        self.assertEqual(actual, [("baseline", name, 10000, 10400, 44, 0.05, False) for name in variants])

    def test_packed_success_quotas_use_disjoint_seed_stripes(self):
        groups = packed_shards("baseline", ["bolt", "nut"], 100, 161, 5, 2, 0.05, False)
        for name in ("bolt", "nut"):
            self.assertEqual([(start, stop, count) for _, variant, start, stop, count, _, _ in groups if variant == name],
                             [(100, 120, 2), (120, 140, 2), (140, 161, 1)])

    def test_family_quota_distributes_remainder_across_variants(self):
        variants = ["train_m30b_tray", "train_m16b_tray", "train_washer_on_bolt"]
        self.assertEqual(variant_quotas(variants, {"tray": 5, "stack": 1}),
                         {"train_m16b_tray": 3, "train_m30b_tray": 2, "train_washer_on_bolt": 1})
        with self.assertRaises(ValueError):
            variant_quotas(variants, {"tray": 1, "stack": 1})

    def test_idle_cap_resets_on_gripper_change(self):
        gate = IdleGate()
        hold = np.zeros(6)
        self.assertEqual(gate.step(hold, 0.0, "close"), (False, True))
        self.assertEqual([gate.step(hold, 0.0, "close") for _ in range(7)],
                         [(True, True)] * 5 + [(True, False)] * 2)
        self.assertEqual(gate.step(hold, 1.0, "close"), (False, True))
        self.assertEqual(gate.step(hold, 1.0, "close"), (True, True))

    def test_recorder_commands_replay_success_across_idle_gaps(self):
        task = "train_m33w_bore_m16"
        env = TrainingEnv(load_tasks(TASKS)[task], load_profile(PROFILE))
        env.render = False
        recorder = Recorder()
        recorder.reset()
        measured_joints = []
        expert = Expert(task, 0.05, env=env, noise_all_moves=True, goal_attempts=1, safe_path_ik=True,
                        record=lambda obs, *_: measured_joints.append(obs.joint_pos.copy()))
        expert.record_command = recorder.capture
        try:
            with patch("tools.recorder_v2.rgb_views", return_value=None):
                self.assertEqual(expert.run(100), "success")
            expected_hash = env.state_hash()
            self.assertLess(len(recorder.rows), len(recorder.commands))
            for row in recorder.rows:
                np.testing.assert_array_equal(row["action.submitted_delta"], recorder.commands[row["step"]])
                np.testing.assert_array_equal(row["action.clean_delta"], row["acts"])
                np.testing.assert_allclose(row["action.commanded_target"][:6],
                                           HOME_Q + np.sum(recorder.commands[:row["step"] + 1], axis=0)[:6],
                                           atol=1e-12, rtol=0)
            obs = env.reset(100, {"profile": "public"})
            for command, expected in zip(recorder.commands, measured_joints, strict=True):
                np.testing.assert_array_equal(obs.joint_pos, expected)
                result = env.step(JointDelta(tuple(command[:6]), float(command[6])))
                obs = result.obs
            np.testing.assert_allclose(env.target, HOME_Q + np.sum(recorder.commands, axis=0)[:6],
                                       atol=1e-12, rtol=0)
            self.assertTrue(result.success)
            self.assertEqual(env.state_hash(), expected_hash)
        finally:
            env.close()

    def test_standing_bolt_and_ordered_sequence(self):
        tasks = load_tasks(TASKS)
        for name, seed in (("train_m16b_bore_m16", 102), ("train_nut_bolt_then_tray", 101)):
            with self.subTest(name=name, seed=seed):
                env = TrainingEnv(tasks[name], load_profile(PROFILE))
                env.render = False
                try:
                    expert = Expert(name, 0.05, env=env, max_steps=1200, noise_all_moves=True, goal_attempts=1,
                                    safe_path_ik=True)
                    self.assertEqual(expert.run(seed), "success")
                    self.assertEqual(env._first_met, sorted(env._first_met))
                    self.assertTrue(all(step >= 0 for step in env._first_met))
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
