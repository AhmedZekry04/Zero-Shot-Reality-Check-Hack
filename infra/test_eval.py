"""Run unit tests in v13; set RC_TEST_ENGINE to also exercise the live eight-task HTTP path."""
from __future__ import annotations

import os
import json
from pathlib import Path
import tempfile
import unittest

from .suite import DEFAULT_SEEDS, MOCK, PACK, PUBLIC, suite_mean, summarize


class EvaluationTest(unittest.TestCase):
    def test_observed_expert_requires_visual_release_before_supported_goal(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_model import load_scene_model
        from policy.scene_perception import PartPose
        from policy.shadow_expert import HeldPartDropped, ObservedExpert, ShadowScene
        from policy.skills import ROBOT_HOME_Q

        fixture = np.array([.59, 0., 0.])
        bolt = PartPose(PartObservation("bolt_m30x100", "bolt", 30, (.72, -.24, -.15), 100),
                        np.array([1., 0., 0.]), None, .9)
        washer = PartPose(PartObservation("washer_m33", "washer", 33, (.7, -.13, -.18)),
                          np.array([0., 0., 1.]), None, .9)
        obs = dict(instruction="Center the washer over the largest hole, then insert the M30 bolt through it.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, joint_vel=[0.] * 6, gripper=1.))
        for observed, reobserved, outcome in ((True, False, "placed"), (False, True, "placed"),
                                               (False, False, "placed"), (False, False, "dropped"),
                                               (False, False, "failed")):
            with self.subTest(observed=observed, reobserved=reobserved, outcome=outcome):
                perception = Mock(fixture=fixture, native_wrist=False, goal_motion=None)
                perception.start.return_value = ([bolt, washer], seat_observations(fixture), [])
                expert = ObservedExpert(ShadowScene(load_scene_model()), perception, Mock())
                expert.pick = Mock(return_value=True)
                expert._confirm_release = Mock(return_value=reobserved)
                expert._refine = Mock(return_value=False)
                goal_indices = []

                def place(name, goal, kind):
                    goal_indices.append(expert.active_goal)
                    if outcome == "dropped":
                        raise HeldPartDropped
                    target, _ = expert.env.seated_pose(goal)
                    rotation = np.eye(3) if name == "washer_m33" else np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
                    expert.env.set_pose(name, target, rotation)
                    expert.measured_release = observed
                    return outcome == "placed"

                expert.place = place
                completed = observed or reobserved
                want = {"dropped": "held_part_dropped", "failed": "unconfirmed_retry"}.get(
                    outcome, "plan_complete" if completed else "unconfirmed_release")
                self.assertEqual(expert.run_observed(obs, ROBOT_HOME_Q), want)
                self.assertEqual(expert.pick.call_count, 2 if completed else 1)
                self.assertTrue(expert.env.ordered)
                self.assertEqual(goal_indices, [0, 1] if completed else [0])
                self.assertEqual(expert._confirm_release.call_count,
                                 0 if observed or outcome != "placed" else 2 if completed else 1)

    def test_observed_release_uses_no_engine_hold_or_contact_state(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.scene_model import load_scene_model
        from policy.shadow_expert import ObservedExpert, ShadowScene

        expert = ObservedExpert(ShadowScene(load_scene_model()), Mock(), Mock())
        expert.palm = Mock(return_value=(np.array([.6, -.2, .25]), np.eye(3)))
        expert.go = Mock()
        self.assertIsNone(expert.env.task.task_id)
        self.assertFalse(expert.env.ordered)
        self.assertEqual(expert.env._contact_parts(), ())
        with patch.dict("sys.modules", {"rc_engine.tasks.tabletop": None}):
            for final in (False, True):
                with self.subTest(final=final):
                    expert.release(final=final)
                    self.assertEqual([call.kwargs["label"] for call in expert.go.call_args_list],
                                     ["release", "back off", "retreat"])
                    self.assertEqual(expert.go.call_args_list[0].kwargs["hold"], 15)
                    expert.go.reset_mock()

    def test_release_confirmation_refines_only_from_a_reached_hover(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.scene_model import load_scene_model
        from policy.shadow_expert import ObservedExpert, ShadowScene

        expert = ObservedExpert(ShadowScene(load_scene_model()), Mock(), Mock())
        goal = Mock()
        expected = np.array([.6, .1, .12])
        expert._release_position = Mock(return_value=expected)
        expert._wrist_down = Mock(side_effect=[False, True])
        expert._refine = Mock(return_value=True)
        expert.grasp = (np.zeros(3), np.eye(3))
        self.assertFalse(expert._confirm_release(goal))
        expert._wrist_down.assert_not_called()
        expert.grasp = None
        self.assertFalse(expert._confirm_release(goal))
        expert._refine.assert_not_called()
        self.assertTrue(expert._confirm_release(goal))
        expert._refine.assert_called_once_with(held=False, expected_position=expected)

    def test_position_only_bolt_reaches_hover_but_needs_axis_to_pick(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_model import load_scene_model
        from policy.scene_perception import PartPose
        from policy.shadow_expert import ObservedExpert, ShadowScene
        from policy.skills import ROBOT_HOME_Q

        pose = PartPose(PartObservation("bolt_m24x70", "bolt", 24, (.7, -.24, -.16), 70), None, None, .9)
        obs = dict(images={}, instruction="Put the bolt in the tray.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, joint_vel=[0.] * 6, gripper=1.))
        fixture = np.array([.59, 0., 0.])
        for refined, ready, reason in (
            (replace(pose, axis=np.array([1., 0., 0.])), True, "unconfirmed_release"),
            (pose, True, "missing_target_or_support"),
            (ValueError("invalid image"), True, "missing_target_or_support"),
            (pose, False, "missing_target_or_support"),
        ):
            with self.subTest(ready=ready, reason=reason, refined=type(refined).__name__):
                perception = Mock(fixture=fixture, native_wrist=True, goal_motion=None)
                perception.start.return_value = ([pose], seat_observations(fixture), [])
                perception.refine_part.side_effect = [refined]
                expert = ObservedExpert(ShadowScene(load_scene_model()), perception, Mock())
                expert._survey = Mock(return_value=[pose])
                expert._wrist_down = Mock(return_value=ready)
                expert._refine_fixture = Mock()
                expert.pick = Mock(return_value=True)
                expert.place = Mock(return_value=True)
                expert._confirm_release = Mock(return_value=False)
                with patch("policy.shadow_expert.frame_triplet", return_value="wrist"):
                    self.assertEqual(expert.run_observed(obs, ROBOT_HOME_Q), reason)
                expert._wrist_down.assert_called_once()
                self.assertEqual(expert.pick.call_count, int(reason == "unconfirmed_release"))

    def test_observed_fixture_uses_wrist_fit_and_keeps_home_on_missing_fit(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.fixture_pose import seat_observations
        from policy.scene_model import load_scene_model
        from policy.shadow_expert import ObservedExpert, ShadowScene

        perception = Mock()
        expert = ObservedExpert(ShadowScene(load_scene_model()), perception, Mock())
        home = np.array([.594, .009, -np.pi / 2])
        fitted = home + [.003, -.008, .02]
        expert.env.observe_fixture(home, seat_observations(home))
        expert._wrist_down = Mock(return_value=True)
        expert.obs = {"images": {}, "proprio": {"joint_pos": [0.] * 6}}
        perception.refine_fixture.side_effect = [None, ValueError("invalid image"), fitted]
        with patch("policy.shadow_expert.frame_triplet", return_value="wrist"):
            for expected in (home, home, fitted):
                expert._refine_fixture()
                np.testing.assert_allclose(expert.env.fixture, expected)
                tray, = [seat for seat in seat_observations(expected) if seat.kind == "tray"]
                np.testing.assert_allclose(expert.env.seats["tray"].xy, tray.position[:2])

    def test_observed_washer_grasp_restores_pick_orientation_after_wrist_motion(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.scene_model import load_scene_model
        from policy.shadow_expert import ObservedExpert, Part, ShadowScene

        expert = ObservedExpert(ShadowScene(load_scene_model()), Mock(native_wrist=True), Mock())
        name = "washer_m33"
        expert.env._parts[name] = SimpleNamespace(part=Part.from_sku(name))
        expert.env.set_pose(name, np.array([.65, -.3, .003]), np.eye(3))
        calls = Mock()
        expert._wrist_down = calls.hover
        expert._refine = calls.refine
        expert.orient_for_pick = calls.orient
        with patch("policy.skills.Expert._grasp_part", side_effect=calls.grasp):
            calls.hover.return_value = True
            expert._grasp_part(name)
            self.assertEqual([call[0] for call in calls.mock_calls], ["hover", "refine", "orient", "grasp"])
            calls.reset_mock()
            calls.hover.return_value = False
            expert._grasp_part(name)
            self.assertEqual([call[0] for call in calls.mock_calls], ["hover", "orient", "grasp"])
            calls.reset_mock()
            expert.perception.native_wrist = False
            expert._grasp_part(name)
            self.assertEqual([call[0] for call in calls.mock_calls], ["grasp"])

    def test_observed_expert_does_not_seat_nut_at_unmeasured_yaw(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_model import load_scene_model
        from policy.scene_perception import PartPose
        from policy.shadow_expert import ObservedExpert, ShadowScene
        from policy.skills import ROBOT_HOME_Q

        fixture = np.array([.59, 0., 0.])
        pose = PartPose(PartObservation("nut_m24", "nut", 24, (.73, -.24, -.176)),
                        np.array([0., 0., 1.]), None, .9)
        obs = dict(images={}, instruction="Seat the M24 nut in its matching pocket.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, joint_vel=[0.] * 6, gripper=1.))
        for measured in (None, 0.):
            with self.subTest(measured=measured):
                perception = Mock(fixture=fixture, native_wrist=False, goal_motion=None)
                perception.start.return_value = ([pose], seat_observations(fixture), [])
                perception.refine_part.side_effect = lambda _, __, guess, **kw: replace(guess, yaw_rad=measured)
                expert = ObservedExpert(ShadowScene(load_scene_model()), perception, Mock())
                expert.pick = Mock(side_effect=lambda *args, **kw: expert._refine(held=False))
                expert.place = Mock()
                expert._confirm_release = Mock(return_value=False)
                with patch("policy.shadow_expert.frame_triplet", return_value="wrist"):
                    want = "unconfirmed_nut_yaw" if measured is None else "unconfirmed_release"
                    self.assertEqual(expert.run_observed(obs, ROBOT_HOME_Q), want)
                self.assertIsNone(perception.refine_part.call_args.args[2].yaw_rad)
                self.assertEqual(expert.place.call_count, int(measured is not None))

    def test_survey_triangulates_a_new_part_only_with_wrist_support(self):
        import numpy as np

        from policy.camera_geometry import calibration, project
        from policy.scene_perception import _survey_center

        target = np.array([.70, -.35, -.16])
        cameras = np.stack([calibration([.70, y, .163], np.eye(3), 61.1)
                            for y in (-.25, -.43, -.33)])
        pixels = np.stack([project(target, cam)[0] for cam in cameras])
        wrist = np.array([True, True, False])
        fit = _survey_center(pixels, np.array([.8, .9, .1]), cameras, wrist, None)
        np.testing.assert_allclose(fit[1], target)
        self.assertIsNone(_survey_center(pixels, np.zeros(3), cameras, wrist, None))
        self.assertIsNone(_survey_center(pixels, np.ones(3), cameras, ~np.ones(3, dtype=bool), None))

    def test_survey_uses_only_reached_poses_and_preserves_empty_fallback(self):
        from unittest.mock import Mock, patch

        from policy.scene_perception import ScenePerception
        from policy.shadow_expert import ObservedExpert

        current, goal = [], []
        scene = ScenePerception.__new__(ScenePerception)
        self.assertIs(scene.survey([], current, goal), current)

        expert = ObservedExpert.__new__(ObservedExpert)
        expert._wrist_down = Mock(side_effect=(False, True))
        expert.obs = {"images": {"wrist": "frame"}, "proprio": {"joint_pos": [1.] * 6}}
        expert.perception = Mock()
        with patch("policy.shadow_expert.frame_triplet", return_value="measured") as frames:
            expert._survey(current, goal)
        frames.assert_called_once_with(expert.obs["images"], native_wrist=True)
        expert.perception.survey.assert_called_once_with([("measured", [1.] * 6)], current, goal)

    def test_goal_change_survey_requires_agreement_between_side_images(self):
        import cv2
        import numpy as np
        from policy.camera_geometry import calibration, project
        from policy.scene_perception import ScenePerception
        from policy.skills import TABLE_Z

        scene = ScenePerception.__new__(ScenePerception)
        current = np.zeros((3, 144, 256, 3), np.uint8)
        goal = current.copy()
        rig = np.stack([calibration([x, -.25, .20], np.eye(3), 61.1)
                        for x in (.61, .65, .70)])
        scene._home_views = current, goal, rig
        center = np.array([.69, -.28, TABLE_Z + .02])
        for i in (0, 2):
            uv, visible = project(center, rig[i])
            self.assertTrue(visible)
            xy = np.rint(uv * [256, 144] - .5).astype(int)
            cv2.circle(current[i], tuple(xy), 3, (255, 255, 255), -1)
            regions = scene.survey_regions()
            self.assertEqual(len(regions), int(i == 2))
        self.assertLess(np.linalg.norm(regions[0] - center[:2]), .012)

    def test_survey_preserves_home_goal_vote_until_side_views_contradict_it(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose, ScenePerception

        sku = "washer_m33"
        pose = PartPose(PartObservation(sku, "washer", 33, (.7, -.2, -.18)), None, None, .9)
        goal = PartPose(PartObservation(sku, "washer", 33, (.6, 0., -.1)), None, None, .9)
        scene = ScenePerception.__new__(ScenePerception)
        scene.detector = Mock(part_ids=[sku])
        scene.detector.landmarks.return_value = (np.zeros((3, 1, 3, 2)), np.zeros((3, 1, 3)), None)
        scene.rig = Mock(return_value=np.zeros((3, 13)))
        frames = np.zeros((3, 144, 256, 3), dtype=np.uint8)
        scene._home_views = frames, frames, scene.rig([])
        scene.goal_motion = {sku: True}
        with patch("policy.scene_perception.goal_differences", side_effect=[{}, {sku: False}]):
            self.assertIs(scene.survey([(frames, [])], [pose], [goal])[0], pose)
            self.assertEqual(scene.goal_motion, {sku: True})
            self.assertIs(scene.survey([(frames, [])], [pose], [goal])[0], pose)
            self.assertEqual(scene.goal_motion, {sku: False})

    def test_scene_loader_uses_weights_before_fallback(self):
        from unittest.mock import patch

        from policy.scene_model import _primitive_model, load_scene_model

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"RC_WEIGHTS_DIR": directory}):
            with patch("builtins.print") as log:
                model = load_scene_model()
            self.assertIn("independent primitive scene", log.call_args.args[0])
            scene = Path(directory) / "scene" / "scene.xml"
            scene.parent.mkdir()
            scene.write_text("not MJCF")
            with self.assertRaises(ValueError):
                load_scene_model()
            with patch("policy.scene_model.mujoco.MjModel") as loader, patch("builtins.print") as log:
                loader.from_xml_path.return_value = model
                self.assertIs(load_scene_model(), model)
            loader.from_xml_path.assert_called_once_with(str(scene))
            self.assertIn("weights organizer scene", log.call_args.args[0])

    def test_independent_scene_mirrors_ur12e_and_updates_mocap_parts(self):
        import mujoco
        import numpy as np

        from policy.instruction_parser import PartObservation
        from policy.scene_model import WORLD_FROM_BASE, load_scene_model
        from policy.scene_perception import PartPose
        from policy.shadow_expert import ShadowScene
        from policy.skills import JOINT_LIMITS, ROBOT_HOME_Q, palm_kinematics

        model = load_scene_model()
        scene = ShadowScene(model)
        np.testing.assert_allclose(model.jnt_range[:6, 1], JOINT_LIMITS)
        np.testing.assert_array_equal(WORLD_FROM_BASE, [0., 0., .187])
        for q in (ROBOT_HOME_Q, ROBOT_HOME_Q + [.2, .15, .2, .1, -.15, .2]):
            scene.update_arm({"joint_pos": q, "joint_vel": [-.1] * 6})
            p, r, _ = palm_kinematics(q)
            np.testing.assert_allclose(scene.data.site_xpos[scene.tip], p + WORLD_FROM_BASE, atol=1e-8)
            np.testing.assert_allclose(scene.data.site_xmat[scene.tip].reshape(3, 3), r, atol=1e-8)
        part = PartObservation("bolt_m24x70", "bolt", 24, (.70, -.18, -.16), 70)
        self.assertFalse(scene.observe_part(PartPose(part, None, None, .9)))
        self.assertFalse(scene.observe_part(PartPose(part, np.array([1., 0., 0.]), None, .4)))
        self.assertTrue(scene.observe_part(PartPose(part, np.array([1., 0., 0.]), None, .9)))
        mujoco.mj_kinematics(model, scene.data)
        np.testing.assert_allclose(scene.data.xpos[scene.part_body[part.part_id]], [.70, -.18, .027])
        self.assertAlmostEqual(scene.bolt_points(part.part_id)["tip"][0], .6575)

    def test_observed_expert_mirrors_grasp_transform_without_replaying_actions(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.scene_model import load_scene_model
        from policy.shadow_expert import ObservedExpert, ShadowScene
        from policy.skills import ROBOT_HOME_Q

        scene = ShadowScene(load_scene_model())
        expert = ObservedExpert(scene, Mock(), Mock())
        expert.active = "nut_m24"
        offset = np.array([0., 0., .12])
        expert.grasp = (offset, np.eye(3))
        q = ROBOT_HOME_Q + [.02, .01, .04, 0., 0., 0.]
        expert.mirror({"proprio": {"joint_pos": q, "joint_vel": [0.] * 6, "gripper": .4}}, q)
        palm, orient = expert.palm()
        np.testing.assert_allclose(scene.part_pose("nut_m24")[0], palm + orient @ offset)
        np.testing.assert_allclose(scene.part_pose("nut_m24")[1], orient)

    def test_served_expert_commands_and_holds_across_episode_resets(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.assembly import Policy
        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_model import load_scene_model
        from policy.scene_perception import PartPose
        from policy.skills import ROBOT_HOME_Q

        perception = Mock(fixture=np.array([.68, -.04, 0.]), goal_motion=None)
        seats = seat_observations(perception.fixture)
        part = PartObservation("bolt_m24x70", "bolt", 24, (.70, -.22, -.16), 70)
        pose = PartPose(part, np.array([1., 0., 0.]), None, .9)
        perception.start.return_value = ([pose], seats, [])
        policy = Policy()
        policy._initialize(perception, load_scene_model())
        obs = dict(episode_id="pick", step=0, instruction="Put the bolt in the tray.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, joint_vel=[0.] * 6, gripper=1.))
        result = policy.act(obs)
        self.assertIsNone(policy.planner.stop_reason)
        action, = result["actions"]
        self.assertGreater(np.linalg.norm(action["values"]), 0.)
        self.assertIs(policy.act(obs), result)
        pick_session = policy.expert

        perception.start.return_value = ([], seats, [])
        result = policy.act(dict(obs, episode_id="empty"))
        self.assertTrue(pick_session.cancelled.is_set())
        self.assertEqual(policy.planner.stop_reason, "no_reliable_plan")
        self.assertEqual(len(result["actions"]), 16)
        self.assertTrue(all(not any(action["values"]) for action in result["actions"]))

        perception.start.side_effect = ValueError("invalid frame")
        result = policy.act(dict(obs, episode_id="invalid"))
        self.assertEqual(policy.planner.stop_reason, "invalid_images_or_perception")
        self.assertTrue(all(not any(action["values"]) for action in result["actions"]))

    def test_recall_requires_three_weak_rays_or_a_strong_geometric_anchor(self):
        import numpy as np

        from policy.camera_geometry import calibration, project
        from policy.scene_perception import _center, _recall_center

        cameras = np.stack([calibration(position, np.eye(3), 60.) for position in
                            ([.4, -.1, .5], [.7, -.3, .55], [1., -.1, .55])])
        truth = np.array([.7, -.1, -.16])
        pixels = np.stack([project(truth, camera)[0] for camera in cameras])
        weak = np.array([.14, .04, .035])
        self.assertIsNone(_center(pixels, weak, cameras))
        point, support = _recall_center(pixels, weak, cameras)
        self.assertTrue(support.all())
        np.testing.assert_allclose(point, truth, atol=1e-8)
        self.assertIsNone(_recall_center(pixels, np.array([.14, .04, 0]), cameras))
        point, support = _recall_center(pixels, np.array([.60, .04, 0]), cameras)
        self.assertEqual(support.tolist(), [True, True, False])
        np.testing.assert_allclose(point, truth, atol=1e-8)
        pixels[1, 1] += .20
        self.assertIsNone(_recall_center(pixels, np.array([.60, .04, 0]), cameras))

    def test_recall_candidate_does_not_replace_same_kind_standard_detection(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.camera_geometry import calibration, project
        from policy.scene_perception import ScenePerception

        cameras = np.stack([calibration(position, np.eye(3), 60.) for position in
                            ([.4, -.1, .5], [.7, -.3, .55], [1., -.1, .55])])
        points = np.array([[.7, -.1, -.16], [.707, -.1, -.16]])
        xy = np.tile(np.stack([project(points, camera)[0] for camera in cameras])[:, :, None], (1, 1, 3, 1))
        prob = np.zeros((3, 2, 3))
        prob[:, :, 0] = [[.75, .14], [.4, .035], [.45, .04]]
        scene = ScenePerception.__new__(ScenePerception)
        scene.rig = Mock(return_value=cameras)
        scene.detector = Mock(part_ids=["bolt_m16x50", "bolt_m24x70"], recall_decoder=True)
        scene.detector.landmarks.return_value = (xy, prob, None)
        self.assertEqual(list(scene.coarse(None, None)), ["bolt_m16x50"])
        prob[:, 0, 0] = 0.
        self.assertEqual(list(scene.coarse(None, None)), ["bolt_m24x70"])
        scene.detector.recall_decoder = False
        self.assertEqual(scene.coarse(None, None), {})

    def test_recall_association_keeps_strongest_peak_among_recoveries(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.scene_perception import ScenePerception

        scene = ScenePerception.__new__(ScenePerception)
        scene.rig = Mock(return_value=np.zeros((3, 13)))
        scene.detector = Mock(part_ids=["bolt_m16x50", "bolt_m24x70"], recall_decoder=True)
        xy, prob = np.zeros((3, 2, 3, 2)), np.zeros((3, 2, 3))
        prob[:, :, 0] = [[.40, .55], [.35, .03], [.30, .00]]
        scene.detector.landmarks.return_value = (xy, prob, None)
        point = np.array([.7, -.1, -.16])
        with (patch("policy.scene_perception._center", return_value=None),
              patch("policy.scene_perception._recall_center",
                    side_effect=[(point, np.array([True, True, True])), (point, np.array([True, True, False]))]),
              patch("policy.scene_perception._axis", return_value=None),
              patch("policy.scene_perception._error", return_value=np.zeros(2))):
            found = scene.coarse(None, None)
        self.assertEqual(list(found), ["bolt_m24x70"])
        self.assertGreaterEqual(found["bolt_m24x70"].probability, .5)

    def test_perception_benchmark_requires_complete_seed_inventory_and_native_wrist(self):
        import numpy as np

        from tools.evaluate_perception import episode_paths, require_native_wrist

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "50201.npz").touch()
            with self.assertRaisesRegex(ValueError, "missing episodes.*50200"):
                episode_paths(directory, range(50200, 50202))
            (directory / "50200.npz").touch()
            self.assertEqual([path.stem for path in episode_paths(directory, range(50200, 50202))],
                             ["50200", "50201"])
            data = {"names": ["bolt"], "wrist": np.zeros((288, 512, 3), dtype=np.uint8)}
            with self.assertRaisesRegex(ValueError, "native 512x288.*wrist frames"):
                require_native_wrist(directory / "50200.npz", data)
            data["hover_wrist"] = data["wrist"][None]
            require_native_wrist(directory / "50200.npz", data)

    def test_perception_benchmark_report_changes_when_checkpoint_changes(self):
        from tools.evaluate_perception import checkpoint_report_name

        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory)
            (weights / "pose.json").write_text("{}")
            (weights / "pose.safetensors").write_bytes(b"initial")
            first = checkpoint_report_name("benchmark.json", weights)
            self.assertEqual(checkpoint_report_name("benchmark.json", weights), first)
            (weights / "pose.safetensors").write_bytes(b"candidate")
            self.assertNotEqual(checkpoint_report_name("benchmark.json", weights), first)

    def test_recall_trace_records_untrained_part_without_losing_peak_evidence(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.camera_geometry import calibration, project
        from tools.diagnose_recall import BASE, trace_scene

        cameras = np.stack([calibration([.6, -.1, .5], np.eye(3), 60.)] * 3)
        target = np.array([.6, -.1, -.16])
        pos, _ = project(target, cameras[0])
        xy = np.tile(pos, (3, 1, 3, 1))
        scores = np.full((3, 1, 3), .14)
        part = SimpleNamespace(name="target", part=SimpleNamespace(part_id="nut_m36"))
        env = Mock(task=SimpleNamespace(parts=[part]))
        env.part_pose.return_value = (target + BASE, None)
        model = Mock()
        model.detector.part_ids = ["nut_m24"]
        model.detector.landmarks.return_value = xy, scores, None
        model.coarse.return_value = {}
        model.rig.return_value = cameras
        with (patch("tools.diagnose_recall.visible_pixels", return_value=np.ones((3, 1), int)),
              patch("tools.diagnose_recall.rig", return_value=cameras),
              patch("tools.diagnose_recall.secondary_peaks", return_value=[[[]], [[]], [[]]])):
            row, = trace_scene(env, model, "public", 50200, None, None)["rows"]
        self.assertEqual(row["miss_bucket"], "untrained_part")
        self.assertFalse(row["detected"])
        self.assertEqual(row["views"][1]["close"], {"nut_m24": .14})

    def test_recall_supplemental_peaks_respect_wrist_input_resolution(self):
        from unittest.mock import Mock

        import numpy as np
        import torch

        from policy.pose_estimator import RGBViews
        from tools.diagnose_recall import secondary_peaks

        inference = Mock(return_value=(torch.ones((1, 1, 1, 1, 7, 7)), None, None))
        detector = Mock(model=inference, device="cpu")
        rgb = np.zeros((3, 144, 256, 3), np.uint8)
        self.assertEqual(len(secondary_peaks(detector, rgb)), 3)
        self.assertEqual([call.args[0].shape[2:4] for call in inference.call_args_list], [(144, 256)] * 3)
        inference.reset_mock()
        secondary_peaks(detector, RGBViews(rgb, np.zeros((288, 512, 3), np.uint8)))
        self.assertEqual([call.args[0].shape[2:4] for call in inference.call_args_list],
                         [(144, 256), (288, 512), (144, 256)])

    def test_scene_checkpoint_decodes_native_wrist_and_keeps_standard_fallback(self):
        import base64
        from io import BytesIO
        from unittest.mock import Mock

        import numpy as np
        from PIL import Image
        import torch

        from policy.pose_estimator import PoseEstimator, RGBViews, frame_triplet

        def image(size):
            with BytesIO() as buffer:
                Image.new("RGB", size).save(buffer, format="JPEG")
                return base64.b64encode(buffer.getvalue())

        field = {name: image((640, 360)) for name in ("left", "wrist", "right")}
        views = frame_triplet(field, native_wrist=True)
        self.assertIsInstance(views, RGBViews)
        self.assertEqual(views.wrist.shape, (288, 512, 3))
        self.assertEqual(views.standard.shape, (3, 144, 256, 3))
        self.assertIsInstance(frame_triplet(field), np.ndarray)
        field["wrist"] = image((256, 144))
        self.assertIsInstance(frame_triplet(field, native_wrist=True), np.ndarray)

        def model(frames):
            batch, n, height, width, _ = frames.shape
            logits = torch.tensor([0., 1., 2.]).expand(batch, n, 1, 3) + n
            return torch.zeros((batch, n, 1, 3, height // 4, width // 4)), logits, torch.zeros((batch, n, 6))

        detector = PoseEstimator.__new__(PoseEstimator)
        detector.device, detector.keypoints, detector.metric_offsets = "cpu", True, True
        detector.part_ids = ["bolt_m24x70"]
        detector.model = Mock(side_effect=model)
        xy, prob, offsets = detector.landmarks(views)
        self.assertEqual(xy.shape, (3, 1, 3, 2))
        self.assertEqual(offsets.shape, (3, 6))
        self.assertLess(prob[1, 0, 0], prob[0, 0, 0])
        self.assertGreater(prob[1, 0, 1], prob[1, 0, 2])
        self.assertEqual([tuple(c.args[0].shape) for c in detector.model.call_args_list],
                         [(1, 2, 144, 256, 3), (1, 1, 288, 512, 3)])

    def test_scene_uses_only_enabled_finite_learned_side_corrections(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.camera_geometry import POSITION_SCALE, ROTATION_SCALE
        from policy.pose_estimator import PoseEstimator
        from policy.scene_perception import ScenePerception
        from policy.skills import ROBOT_HOME_Q

        detector = PoseEstimator.__new__(PoseEstimator)
        detector.metric_offsets = True
        offsets = np.array([POSITION_SCALE] * 3 + [ROTATION_SCALE] * 3)
        np.testing.assert_allclose(detector._normalize_offsets(offsets), 1)
        scene = ScenePerception.__new__(ScenePerception)
        scene.calibrator = Mock()
        scene.detector = Mock()
        scene.detector.learned_calibration = {"left": "fallback", "right": "always"}
        scene.detector.side_correction.return_value = np.array([[.5] * 6, [np.nan] * 6])
        scene.calibrator.estimate.side_effect = [(np.zeros((3, 6)), (17, 20)), (np.zeros((3, 6)), (0, 20))]
        with patch("policy.scene_perception.estimate_fixture", return_value=None):
            scene.calibrate(None, ROBOT_HOME_Q)
            np.testing.assert_array_equal(scene.correction, np.zeros((3, 6)))
            scene.calibrate(None, ROBOT_HOME_Q)
        np.testing.assert_allclose(scene.correction[0], .5)
        np.testing.assert_array_equal(scene.correction[1:], np.zeros((2, 6)))

    def test_scene_batch_prefetch_reuses_one_block_and_keeps_episodes_disjoint(self):
        from concurrent.futures import ThreadPoolExecutor

        import numpy as np

        from infra.scene_batches import SceneBatches, heldout

        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=2) as executor:
            directory = Path(directory)
            episodes = np.arange(70000, 70100).repeat(3)
            fields = ("eps", "frame")
            rows = []
            for i, values in enumerate(np.array_split(episodes, 2)):
                filename = f"{i}.npz"
                np.savez_compressed(directory / filename, eps=values, frame=np.full((len(values), 4 + i), i))
                rows.append({"seed_range": [int(values.min()), int(values.max() + 1)], "file": filename})
            training = SceneBatches(directory, rows, fields, np.random.default_rng(4), executor,
                                    reuse=2, block_shards=1)
            validation = SceneBatches(directory, rows, fields, np.random.default_rng(4), executor,
                                      evaluation=True, block_shards=2)
            first, second, third = (training.sample(300)["eps"] for _ in range(3))
            np.testing.assert_array_equal(np.sort(first), np.sort(second))
            self.assertFalse(set(first) & set(third))
            self.assertFalse(heldout(np.r_[first, second, third]).any())
            widths = set()
            for _ in range(16):
                valid = validation.sample(300)
                widths.add(valid["frame"].shape[1])
                self.assertTrue(heldout(valid["eps"]).all())
                self.assertFalse(set(valid["eps"]) & set(np.r_[first, third]))
            self.assertEqual(widths, {4, 5})

    def test_scene_batches_rejects_empty_card_and_card_with_no_matching_episode_rows(self):
        from concurrent.futures import ThreadPoolExecutor

        import numpy as np

        from infra.scene_batches import SceneBatches, heldout

        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as executor:
            directory = Path(directory)
            with self.assertRaisesRegex(ValueError, "No shards eligible"):
                SceneBatches(directory, [], ("eps",), rng, executor)
            episodes = np.arange(70000, 70100)
            np.savez_compressed(directory / "only-heldout.npz", eps=episodes[heldout(episodes)])
            rows = [{"seed_range": [70000, 70100], "file": "only-heldout.npz"}]
            batches = SceneBatches(directory, rows, ("eps",), rng, executor)
            with self.assertRaisesRegex(ValueError, "No matching scene rows"):
                batches.sample(24)

    def test_goal_difference_resolves_ambiguous_part_without_overriding_language(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.camera_geometry import calibration, project
        from policy.goal_difference import goal_differences
        from policy.instruction_parser import PartObservation, SeatObservation, parse_instruction
        from policy.scene_perception import ScenePerception
        from policy.skills import ROBOT_HOME_Q

        def bolt(size, x, y):
            return PartObservation(f"bolt_m{size}", "bolt", size, (x, y, -1.), 70)

        a, b = bolt(16, -.30, -.20), bolt(24, -.30, .20)
        g_a, g_b = bolt(16, .30, -.20), bolt(24, .30, .20)
        current, goal = ({p.part_id: p for p in parts} for parts in ((a, b), (g_a, g_b)))
        cameras = np.array([calibration([x, 0, 0], np.eye(3), 60.) for x in (0., .05, -.05)])
        frames = np.zeros((3, 144, 256, 3), dtype=np.uint8)
        goal_frames = frames.copy()
        for j, camera in enumerate(cameras):
            for p, images in ((a, frames), (g_a, goal_frames)):
                xy, _ = project(np.array(p.position), camera)
                x, y = (xy * [256, 144]).astype(int)
                images[j, y - 4:y + 5, x - 4:x + 5] = 180
        seats = [SeatObservation("tray", "tray", None, g_a.position)]
        instruction = "Put the bolt in the tray."
        self.assertEqual(parse_instruction(instruction, [a, b], seats, [g_a, g_b]), [])
        motion = goal_differences(frames, goal_frames, cameras, current, goal, (0, 1, 2))
        self.assertEqual(motion, {a.part_id: True, b.part_id: False})
        plan = parse_instruction(instruction, [a, b], seats, [g_a, g_b], goal_motion=motion)
        self.assertEqual([step.pair for step in plan], [(a.part_id, "tray")])
        self.assertTrue(plan[0].used_goal)
        plan = parse_instruction("Put the M24 bolt in the tray.", [a, b], seats, [g_a, g_b], goal_motion=motion)
        self.assertEqual([step.pair for step in plan], [(b.part_id, "tray")])
        self.assertFalse(plan[0].used_goal)
        self.assertEqual(goal_differences(frames, goal_frames, cameras, current, goal, (1,)), {})
        self.assertEqual(goal_differences(frames, goal_frames, cameras, current, {}, (0, 1, 2)), {})
        with self.assertRaisesRegex(ValueError, "same view and image dimensions"):
            goal_differences(frames, goal_frames[1:], cameras, current, goal, (0, 2))

        frames[1] = goal_frames[1] = 0
        scene = ScenePerception.__new__(ScenePerception)
        scene.fixture = None
        scene.calibrate = Mock()
        scene.rig = Mock(return_value=cameras)
        for delta, expected in ((.005, None), (.02, True)):
            scene.coarse = Mock(side_effect=[
                {key: SimpleNamespace(part=part) for key, part in poses.items()}
                for poses in (current, goal)
            ])
            joints = ROBOT_HOME_Q.copy()
            joints[0] += delta
            with patch("policy.scene_perception.frame_triplet", side_effect=[frames, goal_frames]):
                scene.start({"images": {}, "goal": {}, "proprio": {"joint_pos": joints.tolist()}})
            self.assertEqual(scene.goal_motion.get(a.part_id), expected)

    def test_assembly_empty_grasp_retries_with_offset_then_reapproaches_and_holds(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.assembly import AssemblyPlanner
        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose
        from policy.skills import ROBOT_HOME_Q

        part = PartPose(PartObservation("bolt_m16x50", "bolt", 16, (.80, -.16, -.17), 50),
                        np.array([1., 0., 0.]), 0., .95)
        perception = Mock()
        perception.fixture = np.array([.59, 0., -np.pi / 2])
        perception.start.return_value = ([part], seat_observations(perception.fixture), [])
        perception.refine_part.side_effect = lambda _, __, pose: replace(pose)
        planner = AssemblyPlanner(perception)
        obs = dict(images={}, instruction="Put the bolt in the tray.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, gripper=0.0))
        with patch("policy.assembly.frame_triplet", return_value=None):
            plan = planner._sequence(obs)
            moves = [next(plan)]
            with self.assertRaises(StopIteration):
                for _ in range(20):
                    moves.append(plan.send(obs))
        picks = [move.position for move in moves if move.tolerance == .004]
        self.assertEqual(len(picks), 4)
        self.assertEqual(perception.refine_part.call_count, 4)
        np.testing.assert_allclose(picks[0], picks[1])
        np.testing.assert_allclose(picks[0], picks[3])
        self.assertAlmostEqual(np.linalg.norm(picks[2] - picks[0]), .003)
        self.assertEqual(len([move for move in moves if move.hold == 10]), 3)
        self.assertEqual(planner.stop_reason, "empty_grasp")

    def test_assembly_retries_wrist_confirmed_placement_miss_from_safe_bench_pose(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.assembly import AssemblyPlanner
        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose
        from policy.skills import ROBOT_HOME_Q

        part = PartPose(PartObservation("bolt_m16x50", "bolt", 16, (.80, -.16, -.17), 50),
                        np.array([1., 0., 0.]), 0., .95)
        perception = Mock()
        perception.fixture = np.array([.59, 0., -np.pi / 2])
        perception.start.return_value = ([part], seat_observations(perception.fixture), [])
        perception.refine_fixture.return_value = perception.fixture
        perception.refine_part.side_effect = lambda _, __, pose, **kw: replace(pose)
        obs = dict(images={}, instruction="Put the bolt in the tray.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, gripper=.5))
        on_fixture = replace(part, part=replace(part.part, position=(.59, -.06, -.08)))
        for name, candidate, expected, pickups in (
            ("off bench", on_fixture, "placement_miss_unsafe_regrasp", 1),
            ("bench", part, "plan_complete", 2),
            ("no positive evidence", None, "plan_complete", 1),
        ):
            with self.subTest(name=name), patch("policy.assembly.frame_triplet", return_value=None):
                planner = AssemblyPlanner(perception)
                perception.coarse.side_effect = [{part.part.part_id: candidate} if candidate else {}, {}]
                plan = planner._sequence(obs)
                moves = [next(plan)]
                with self.assertRaises(StopIteration):
                    for _ in range(26):
                        moves.append(plan.send(obs))
                self.assertEqual(planner.stop_reason, expected)
                self.assertEqual(sum(move.tolerance == .004 for move in moves), pickups)

    def test_assembly_retry_can_be_cut_short_by_act_reserve(self):
        from unittest.mock import Mock

        from policy.assembly import Policy, STOP_PLANNING
        from policy.skills import MotionLimiter, ROBOT_HOME_Q

        policy = Policy()
        policy._initialize(Mock())
        policy.episode = "retry"
        policy.motion = MotionLimiter()
        policy.responses = {}
        policy.act_seconds = STOP_PLANNING
        policy.planner.act = Mock()
        obs = dict(episode_id="retry", step=3,
                   proprio=dict(joint_pos=ROBOT_HOME_Q, joint_vel=[0.] * 6, gripper=.5))
        result = policy.act(obs)
        self.assertEqual(policy.planner.stop_reason, "act_budget_reserve")
        policy.planner.act.assert_not_called()
        self.assertTrue(all(a["gripper"] == .5 and a["values"] == [0.] * 6 for a in result["actions"]))

    def test_pose_budget_resumes_only_matching_configuration(self):
        from infra.pose_noise_budget import budget_config_hash, read_journal

        row = dict(task="bolt_to_tray", pos_mm=0, yaw_deg=0, seed=50100)
        config_hash = budget_config_hash("a" * 40)
        other_hash = budget_config_hash("b" * 40)
        self.assertNotEqual(config_hash, other_hash)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repetitions.jsonl"
            self.assertEqual(read_journal(path, config_hash), {})
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "incompatible or unversioned budget configuration"):
                read_journal(path, config_hash)
            row["config_hash"] = config_hash
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(read_journal(path, config_hash), {("bolt_to_tray", 0, 0, 50100): row})
            with self.assertRaisesRegex(ValueError, "incompatible or unversioned budget configuration"):
                read_journal(path, other_hash)

    def test_pose_budget_perturbs_direct_seat_reads_without_modifying_physics(self):
        from types import SimpleNamespace

        import numpy as np
        from rc_engine.tasks.fixture import Seat

        from infra.pose_noise_budget import Bias, PerceivedEnv

        seat = Seat("m24", "hole_vertical", (0.6, -0.2), 0.01, 0.05)
        env = SimpleNamespace(seats={"m24": seat}, fixture_mocap=0,
                              data=SimpleNamespace(mocap_pos=np.array([[0.5, -0.2, 0.0]])))
        self.assertIs(PerceivedEnv(env, "fixture", (0, 0)).seats, env.seats)
        perceived = PerceivedEnv(env, "fixture", (5, 10))
        perceived.biases = {"fixture": Bias(np.array([0.002, -0.003, 0.005]), np.pi / 2)}
        shifted = perceived.seats["m24"]
        np.testing.assert_allclose([*shifted.xy, shifted.floor_z, shifted.top_z],
                                   [0.502, -0.103, 0.015, 0.055])
        self.assertIs(env.seats["m24"], seat)
        env.seats.clear()
        self.assertEqual(perceived.seats, {})

    def test_assembly_load_uses_evaluator_weights_or_judged_default(self):
        from unittest.mock import patch

        from infra.eval import policy_env
        from policy.assembly import Policy

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy_paths = (("HOME", str(root / "home")), ("TMPDIR", str(root / "tmp")))
            with patch("infra.eval.POLICY_ENV", policy_paths):
                env = policy_env(root, root / "provided-weights")
            cases = ((env, root / "provided-weights"), ({}, Path("/weights")))
            for environ, expected in cases:
                with (self.subTest(expected=expected), patch.dict(os.environ, environ, clear=True),
                      patch("policy.scene_perception.SideCalibrator") as calibrator,
                      patch("policy.scene_perception.PoseEstimator") as detector):
                    Policy().load()
                    calibrator.assert_called_once_with(expected)
                    detector.assert_called_once_with(expected, device="cpu")

    def test_assembly_holds_on_uncertain_perception_and_resets_episode_budget(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.assembly import Policy
        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose
        from policy.skills import ROBOT_HOME_Q

        pose = PartPose(PartObservation("bolt_m16x50", "bolt", 16, (0.73, -0.16, -0.17), 50),
                        np.array([1., 0., 0.]), 0., 0.49)
        perception = Mock()
        perception.start.return_value = ([pose], [], [])
        policy = Policy()
        policy._initialize(perception)
        obs = dict(episode_id="first", step=0, instruction="Put the bolt in the tray.",
                   proprio=dict(joint_pos=ROBOT_HOME_Q, joint_vel=[0.] * 6, gripper=1.))
        action = policy.act(obs)
        self.assertEqual(policy.planner.stop_reason, "no_reliable_plan")
        self.assertEqual(len(action["actions"]), 16)
        self.assertTrue(all(np.linalg.norm(a["values"]) < 1e-8 for a in action["actions"]))
        self.assertIs(policy.act(obs), action)
        perception.start.assert_called_once()
        policy.act_seconds = 89
        perception.start.side_effect = ValueError("invalid frame")
        policy.act(dict(obs, episode_id="second"))
        self.assertLess(policy.act_seconds, 1)
        self.assertEqual(policy.planner.stop_reason, "invalid_images_or_perception")

    def test_assembly_refines_pick_and_seat_at_separate_hovers(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.assembly import AssemblyPlanner
        from policy.fixture_pose import seat_observations
        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose
        from policy.skills import ROBOT_HOME_Q

        def pose(x):
            return PartPose(PartObservation("bolt_m16x50", "bolt", 16, (x, -0.16, -0.17), 50),
                            np.array([1., 0., 0.]), 0., 0.95)

        perception = Mock()
        perception.fixture = np.array([0.59, 0., -np.pi / 2])
        perception.start.return_value = ([pose(0.73)], seat_observations(perception.fixture), [])
        perception.refine_part.return_value = pose(0.735)
        perception.refine_fixture.return_value = perception.fixture + [0., 0.003, 0.]
        planner = AssemblyPlanner(perception)
        obs = dict(images={}, instruction="Put the bolt in the tray.", proprio=dict(
            joint_pos=ROBOT_HOME_Q, gripper=0.5))
        with patch("policy.assembly.frame_triplet", return_value=None):
            plan = planner._sequence(obs)
            hover = next(plan)
            perception.refine_part.assert_not_called()
            pick = plan.send(obs)
            self.assertAlmostEqual(pick.position[0] - hover.position[0], 0.005)
            perception.refine_part.assert_called_once()
            for _ in range(4):
                place_hover = plan.send(obs)
            perception.refine_fixture.assert_not_called()
            place = plan.send(obs)
            perception.refine_fixture.assert_called_once()
            self.assertAlmostEqual(place.position[1] - place_hover.position[1], 0.003)
            pick_call, carry_call = perception.refine_part.call_args_list
            self.assertEqual(pick_call.kwargs, {})
            self.assertEqual(carry_call.kwargs, {"expected_z": carry_call.args[2].part.position[2]})

    def test_assembly_converges_to_a_guarded_hover_from_home(self):
        import numpy as np
        from rc_engine.env import JointDelta
        from rc_engine.tasks import builtin_catalog

        from policy.assembly import Policy
        from policy.camera import _Move
        from policy.skills import palm_kinematics

        env = builtin_catalog().make("bolt_to_tray")
        env.render = False
        self.addCleanup(env.close)
        raw = env.reset(50301, {"profile": "public"})
        _, rotation, _ = palm_kinematics(raw.joint_pos)
        target = np.array([0.649, -0.358, 0.029])
        policy = Policy()
        policy._initialize(None)

        def plan(_):
            yield _Move(target, rotation, 1.)
            policy.planner._stop("hover_reached")

        policy.planner._sequence = plan
        step = 0
        while step < 180 and policy.planner.stop_reason is None:
            obs = dict(episode_id="hover", step=step, proprio=dict(
                joint_pos=raw.joint_pos, joint_vel=raw.joint_vel, gripper=raw.gripper))
            for action in policy.act(obs)["actions"]:
                result = env.step(JointDelta(tuple(action["values"]), action["gripper"]))
                self.assertIsNone(result.limits.get("protective_stop"))
                raw = result.obs
                step += 1
        self.assertEqual(policy.planner.stop_reason, "hover_reached")
        self.assertLess(np.linalg.norm(raw.ee_pos - target), 0.01)

    def test_fixed_bench_pnp_recovers_calibrated_camera_and_rejects_sparse_matches(self):
        import numpy as np

        from policy.camera_geometry import SIDE, calibrated_rig, project
        from policy.side_calibration import SIZE, _fit
        from policy.skills import ROBOT_HOME_Q

        nominal = SIDE[1]
        corrections = np.zeros((3, 6))
        corrections[2] = [0.5, -0.4, 0.3, -0.6, 0.25, 0.4]
        actual = calibrated_rig(ROBOT_HOME_Q, corrections)[2]
        rng = np.random.default_rng(42)
        points = rng.uniform([0.4, -0.35, -0.18], [0.82, 0.15, -0.02], (80, 3))
        xy, visible = project(points, actual)
        points, px = points[visible], xy[visible] * SIZE - 0.5
        fitted, count, residual = _fit(points, px, nominal)
        self.assertEqual(count, len(px))
        self.assertLess(residual, 1e-4)
        np.testing.assert_allclose(fitted, actual, atol=1e-5)
        self.assertIsNone(_fit(points[:8], px[:8], nominal))

    def test_fixture_seats_follow_detected_fixture_and_blank_image_has_no_fixture(self):
        import numpy as np

        from policy.camera_geometry import camera_rig
        from policy.fixture_pose import NOMINAL, estimate_fixture, seat_observations
        from policy.skills import ROBOT_HOME_Q

        baseline = seat_observations(NOMINAL)
        shifted = seat_observations(NOMINAL + [0.02, -0.03, 0.])
        self.assertEqual([s.seat_id for s in shifted], [s.seat_id for s in baseline])
        for old, new in zip(baseline, shifted, strict=True):
            np.testing.assert_allclose(np.subtract(new.position, old.position), [0.02, -0.03, 0.])
        cameras = camera_rig(ROBOT_HOME_Q)
        self.assertIsNone(estimate_fixture(np.zeros((3, 144, 256, 3), dtype=np.uint8), cameras))

    def test_fixture_silhouette_bounds_sampling_at_the_camera_plane(self):
        from unittest.mock import patch

        import numpy as np

        from policy.fixture_pose import SIZE, _base, _silhouette

        fixture = np.array([0.59, 0., 0.])
        rotation = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
        camera = np.r_[0.55, 0., -0.08, rotation.ravel(), 55.]
        linspace = np.linspace

        def bounded(start, end, count):
            self.assertLessEqual(count, SIZE.max())
            return linspace(start, end, count)

        with patch("policy.fixture_pose.np.linspace", side_effect=bounded) as sample:
            corners, _ = _silhouette(fixture, camera)
            self.assertGreater(sample.call_count, 0)
        self.assertTrue((_base(corners, fixture)[:, 0] - camera[0] > 0.01).all())
        camera[0] += 1
        self.assertEqual(_silhouette(fixture, camera)[0].shape, (0, 3))

    def test_hover_rays_refine_target_only_with_a_consistent_visible_wrist(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.camera_geometry import camera_rig, project
        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose, ScenePerception
        from policy.skills import ROBOT_HOME_Q

        scene = ScenePerception.__new__(ScenePerception)
        scene.correction = np.zeros((3, 6))
        scene.detector = Mock(part_ids=["bolt_m16x50"])
        fixture = np.array([0.73, -0.15, -0.17])
        points = fixture + np.array([[0., 0., 0.], [-0.025, 0., 0.], [0.025, 0., 0.]])
        rig = camera_rig(ROBOT_HOME_Q)
        xy = np.stack([project(points, cam)[0] for cam in rig])[:, None]
        confidence = np.ones((3, 1, 3))
        scene.detector.landmarks.return_value = (xy, confidence, None)
        coarse = PartPose(PartObservation("bolt_m16x50", "bolt", 16, (0.73, -0.16, -0.17), 50),
                          np.array([1., 0., 0.]), 0., 1.)
        frames = np.zeros((3, 144, 256, 3), dtype=np.uint8)
        fit = scene.refine_part(frames, ROBOT_HOME_Q, coarse)
        np.testing.assert_allclose(fit.part.position, fixture, atol=1e-7)
        shifted = points + [0., 0.03, 0.]
        scene.detector.landmarks.return_value = (np.stack([project(shifted, cam)[0] for cam in rig])[:, None],
                                                 confidence, None)
        self.assertIs(scene.refine_part(frames, ROBOT_HOME_Q, coarse), coarse)
        scene.detector.landmarks.return_value = (xy, confidence, None)
        confidence[1] = 0.
        self.assertIs(scene.refine_part(frames, ROBOT_HOME_Q, coarse), coarse)

    def test_refine_carried_bolt_at_expected_height_without_widening_bench_gate(self):
        from dataclasses import replace
        from unittest.mock import Mock

        import numpy as np

        from policy.camera_geometry import camera_rig, project
        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose, ScenePerception
        from policy.skills import ROBOT_HOME_Q, TABLE_Z

        scene = ScenePerception.__new__(ScenePerception)
        scene.correction = np.zeros((3, 6))
        scene.detector = Mock(part_ids=["bolt_m16x50"])
        center = np.array([0.73, -0.15, TABLE_Z + 0.33])
        points = center + np.array([[0., 0., 0.], [0., 0., -0.025], [0., 0., 0.025]])
        rig = camera_rig(ROBOT_HOME_Q)
        xy = np.stack([project(points, cam)[0] for cam in rig])[:, None]
        scene.detector.landmarks.return_value = (xy, np.ones((3, 1, 3)), None)
        estimated = center + [0.002, 0., -0.004]
        coarse = PartPose(PartObservation("bolt_m16x50", "bolt", 16, tuple(estimated), 50),
                          np.array([0., 0., 1.]), None, 1.)
        frames = np.zeros((3, 144, 256, 3), dtype=np.uint8)
        self.assertIs(scene.refine_part(frames, ROBOT_HOME_Q, coarse), coarse)
        fit = scene.refine_part(frames, ROBOT_HOME_Q, coarse, expected_z=estimated[2])
        np.testing.assert_allclose(fit.part.position, center, atol=1e-7)
        self.assertIs(scene.refine_part(frames, ROBOT_HOME_Q, coarse, expected_z=estimated[2] + 0.02), coarse)
        distant = replace(coarse, part=replace(coarse.part, position=tuple(estimated + [0.02, 0., 0.])))
        self.assertIs(scene.refine_part(frames, ROBOT_HOME_Q, distant, expected_z=estimated[2]), distant)
        slipped = replace(coarse, part=replace(coarse.part, position=tuple(center + [0., 0., .045])))
        self.assertIs(scene.refine_part(frames, ROBOT_HOME_Q, slipped, expected_z=center[2] + .045), slipped)
        fit = scene.refine_part(frames, ROBOT_HOME_Q, slipped, expected_z=center[2] + .045, search_radius=.10)
        np.testing.assert_allclose(fit.part.position, center, atol=1e-7)

    def test_observed_held_refinement_detaches_a_supported_slip_but_not_an_empty_frame(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.scene_model import WORLD_FROM_BASE, load_scene_model
        from policy.shadow_expert import HeldPartDropped, ObservedExpert, ShadowScene

        perception = Mock(native_wrist=True)
        expert = ObservedExpert(ShadowScene(load_scene_model()), perception, Mock())
        name = expert.active = "bolt_m16x50"
        start = np.array([.7, -.2, .3])
        expert.env._parts[name] = Mock()
        expert.env._parts[name].part.length = .05
        expert.env.set_pose(name, start, np.eye(3))
        expert.obs = {"images": {}, "proprio": {"joint_pos": [0.] * 6}}
        expert.grasp = (np.zeros(3), np.eye(3))
        perception.refine_part.side_effect = lambda _, __, guess, **options: guess
        with patch("policy.shadow_expert.frame_triplet", return_value="wrist"):
            self.assertFalse(expert._refine(held=True))
            self.assertIsNotNone(expert.grasp)
            moved = start - [0., 0., .045]
            perception.refine_part.side_effect = lambda _, __, guess, **options: replace(
                guess, part=replace(guess.part, position=tuple(moved - WORLD_FROM_BASE)))
            with patch("policy.skills.Expert.go") as go, self.assertRaises(HeldPartDropped):
                expert.go(label="carry")
                expert.go(label="lower")
            go.assert_called_once_with(label="carry")
        self.assertIsNone(expert.grasp)
        np.testing.assert_allclose(expert.env.part_pose(name)[0], moved)

    def test_observed_bore_approach_aborts_when_vision_finds_a_slipped_bolt(self):
        from dataclasses import replace
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.scene_model import WORLD_FROM_BASE, load_scene_model
        from policy.shadow_expert import HeldPartDropped, ObservedExpert, Part, ShadowScene

        expert = ObservedExpert(ShadowScene(load_scene_model()), Mock(native_wrist=True), Mock())
        name = expert.active = "bolt_m16x50"
        start, rotation = np.array([.60, -.20, .30]), np.eye(3)
        expert.env._parts[name] = SimpleNamespace(part=Part.from_sku(name))
        expert.obs = {"images": {}, "proprio": {"joint_pos": [0.] * 6}}
        expert.raw = SimpleNamespace(gripper=.4)
        expert.palm = Mock(return_value=(start, rotation))
        expert.q_tgt = np.zeros(6)
        expert.forearm_wrist_geoms = Mock(return_value=(-1, -1))
        expert.ik = lambda q, p, r, *, iters: np.r_[p, 0., 0., 0.]
        expert.fk = lambda q: (q[:3], rotation)
        above = start + [0.15, 0., 0.]

        for drop in (True, False, None):
            with self.subTest(drop=drop):
                expert.env.set_pose(name, start, rotation)
                expert.grasp = (np.zeros(3), rotation)
                seen = start - [0., 0., .045] if drop else start.copy()

                def observe(_, __, guess, **options):
                    self.assertEqual(options["search_radius"], .10)
                    return (guess if drop is None else
                            replace(guess, part=replace(guess.part, position=tuple(seen - WORLD_FROM_BASE))))

                expert.perception.refine_part.side_effect = observe
                with patch("policy.shadow_expert.frame_triplet", return_value="wrist"), patch("policy.skills.Expert.go") as go:
                    if drop:
                        with self.assertRaises(HeldPartDropped):
                            expert.approach_washer_bore(name, above, above)
                        self.assertEqual(go.call_count, 1)
                        self.assertIsNone(expert.grasp)
                        np.testing.assert_allclose(expert.env.part_pose(name)[0], seen)
                    else:
                        self.assertTrue(expert.approach_washer_bore(name, above, above))
                        self.assertGreater(go.call_count, 1)
                        self.assertIsNotNone(expert.grasp)
                    self.assertEqual(go.call_args_list[0].kwargs["label"], "approach bore")

    def test_observed_bore_front_clearance_blocks_near_plane_before_sending_action(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.shadow_expert import BoreFrontClearanceLost, ObservedExpert

        expert = ObservedExpert.__new__(ObservedExpert)
        joints, action = np.zeros(6), np.full(6, .01)
        expert.obs = {"proprio": {"joint_pos": joints}}
        expert.exchange = Mock(return_value=(expert.obs, joints))
        expert.mirror = Mock()
        expert.grasp = None
        expert.steps = 0

        for phase, front, blocked in (("approach bore", .924, False),
                                      ("approach bore", .926, True),
                                      ("carry", .926, False)):
            with self.subTest(phase=phase, front=front):
                expert.phase = phase
                with patch("policy.shadow_expert.arm_box_points", return_value=np.array([[front, 0., 0.]])) as points:
                    if blocked:
                        with self.assertRaises(BoreFrontClearanceLost):
                            expert.step(action, 0., True)
                        expert.exchange.assert_not_called()
                    else:
                        expert.step(action, 0., True)
                        expert.exchange.assert_called_once_with(action, 0.)
                    if phase == "approach bore":
                        points.assert_called_once_with(joints)
                    else:
                        points.assert_not_called()
                expert.exchange.reset_mock()

    def test_wrist_position_refinement_preserves_available_coarse_yaw(self):
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.instruction_parser import PartObservation
        from policy.scene_perception import PartPose, ScenePerception

        scene = ScenePerception.__new__(ScenePerception)
        scene.rig = Mock()
        scene.detector = Mock(part_ids=["nut_m24"])
        scene.detector.landmarks.return_value = (np.zeros((3, 1, 3, 2)), np.zeros((3, 1, 3)), None)
        coarse = PartPose(PartObservation("nut_m24", "nut", 24, (0.7, -0.1, -0.17)),
                          np.array([0., 0., 1.]), 0.3, 1.0)
        point = np.array([0.703, -0.1, -0.17])
        with (patch("policy.scene_perception._center", return_value=(point, None)),
              patch("policy.scene_perception._axis", return_value=None),
              patch("policy.scene_perception._nut_yaw", side_effect=[None, 0.2])):
            fallback = scene.refine_part(None, None, coarse)
            np.testing.assert_array_equal(fallback.part.position, point)
            self.assertEqual(fallback.yaw_rad, 0.3)
            self.assertEqual(scene.refine_part(None, None, coarse).yaw_rad, 0.2)

    def test_coarse_center_accepts_wrist_and_side_without_endpoints_and_suppresses_duplicate_sku(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.camera_geometry import camera_rig, project
        from policy.scene_perception import ScenePerception
        from policy.skills import ROBOT_HOME_Q

        scene = ScenePerception.__new__(ScenePerception)
        scene.correction = np.zeros((3, 6))
        scene.detector = Mock(part_ids=["bolt_m16x50", "bolt_m24x70"])
        point = np.array([0.73, -0.15, -0.17])
        rig = camera_rig(ROBOT_HOME_Q)
        xy = np.repeat(np.stack([project(point, cam)[0] for cam in rig])[:, None, None], 2, axis=1)
        xy = np.repeat(xy, 3, axis=2)
        confidence = np.zeros((3, 2, 3))
        confidence[1:, :, 0] = [[0.45, 0.3], [0.18, 0.15]]
        scene.detector.landmarks.return_value = (xy, confidence, None)
        frames = np.zeros((3, 144, 256, 3), dtype=np.uint8)
        estimates = scene.coarse(frames, ROBOT_HOME_Q)
        self.assertEqual(set(estimates), {"bolt_m16x50"})
        fit = estimates["bolt_m16x50"]
        np.testing.assert_allclose(fit.part.position, point, atol=1e-7)
        self.assertIsNone(fit.axis)
        self.assertIsNone(fit.yaw_rad)
        confidence[2] = 0
        self.assertEqual(scene.coarse(frames, ROBOT_HOME_Q), {})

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

    def test_expert_synchronizes_fast_transit_at_the_joint_step_limit(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        expert.debug = False
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert.q_tgt, expert.setp = np.zeros(6), np.zeros(3)
        expert.ik = Mock(return_value=np.array([0.10, 0.05, 0, 0, 0, 0]))
        expert.step = Mock()

        expert.go([0, 0], 0, np.eye(3), 0.0, max_steps=1, transit=True, fast_transit=True)
        np.testing.assert_allclose(expert.step.call_args.args[0], [0.05, 0.025, 0, 0, 0, 0])
        self.assertTrue(expert.fast_transit)

        expert.go([0, 0], 0, np.eye(3), 0.0, max_steps=1)
        np.testing.assert_allclose(expert.step.call_args.args[0], [0.045, 0.0225, 0, 0, 0, 0])
        self.assertFalse(expert.fast_transit)

    def test_expert_places_a_tray_bolt_without_a_final_retreat(self):
        from tools.expert import Expert

        expert = Expert("bolt_to_tray", 0, False, False, max_steps=1200, headless=True)
        phases = set()
        expert.record_command = lambda current, _delta, _grip: phases.add(current.phase)
        try:
            self.assertEqual(expert.run(1), "success")
            self.assertLess(expert.steps, 150)
            self.assertNotIn("retreat", phases)
            self.assertIsNone(expert.protective_stop)
        finally:
            expert.env.close()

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
        expert.env.bolt_points.return_value = {"tip": np.zeros(3), "under_head": np.zeros(3),
                                               "axis": np.array([0.0, 0.0, 1.0])}
        expert.env._tray_slots.return_value = {}
        expert.env.task.part.return_value.part.length = 0.05
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert.go = Mock()
        expert.align_bolt = expert.orient_for_descent = Mock()
        expert.approach_washer_bore = Mock(return_value=True)
        expert.release = Mock()
        goal = SimpleNamespace(on=None, pose="standing", seat="")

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
        expert.go.reset_mock()
        displaced = np.array([0.01, 0.0, 0.0])
        expert.env.bolt_points.return_value.update(tip=displaced, under_head=displaced)
        expert.env.part_pose.return_value = displaced, np.eye(3)
        expert.place_vertical_bolt("bolt", goal)
        correction = expert.go.call_args_list[-3]
        self.assertEqual(correction.kwargs["label"], "align bore")
        np.testing.assert_allclose(correction.args[0], [-0.01, 0.0])
        expert.go.reset_mock()
        expert.release.reset_mock()
        expert.approach_washer_bore.return_value = False
        self.assertIs(expert.place_vertical_bolt("bolt", goal), False)
        expert.go.assert_not_called()
        expert.release.assert_not_called()

    def test_expert_settles_only_the_final_pick_orientation_for_three_steps(self):
        from unittest.mock import Mock

        import numpy as np

        from policy.skills import Expert, rotate

        expert = Expert.__new__(Expert)
        expert.home_r = np.eye(3)
        expert.palm = Mock(return_value=(np.array([0.55, -0.25, 0.35]), rotate(np.array([1., 0., 0.]), 0.8)))
        expert.go = Mock()

        expert.orient_for_pick()

        turns = [call for call in expert.go.call_args_list if call.kwargs["label"] == "orient for pick"]
        self.assertEqual([call.kwargs["settle_steps"] for call in turns], [2, 2, 3])
        np.testing.assert_allclose(turns[-1].args[2], expert.home_r, atol=1e-12)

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
        expert.env._parts = {"washer": SimpleNamespace(part=SimpleNamespace(shape="washer", thickness=0.004))}
        expert.env.part_pose.return_value = np.zeros(3), np.eye(3)
        expert.palm = Mock(return_value=(np.zeros(3), np.eye(3)))
        expert.pad_tip = 0.15
        expert.go = Mock()

        self.assertFalse(expert.pick("washer"))
        grasp_heights = [call.args[1] for call in expert.go.call_args_list
                         if call.kwargs["label"] in ("descend", "close")]
        self.assertEqual(len(grasp_heights), 4)
        np.testing.assert_allclose(grasp_heights, EXPERT_TABLE_Z + expert.pad_tip + 0.001)

        expert.go.reset_mock()
        support = EXPERT_TABLE_Z + 0.10
        expert.env.part_pose.return_value = np.array([0.5, -0.1, support + 0.002]), np.eye(3)
        self.assertFalse(expert.pick("washer"))
        grasp_heights = [call.args[1] for call in expert.go.call_args_list
                         if call.kwargs["label"] in ("descend", "close")]
        self.assertEqual(len(grasp_heights), 4)
        np.testing.assert_allclose(grasp_heights, support + expert.pad_tip + 0.001)

    def test_expert_ends_close_only_after_the_gripper_joint_settles_on_the_part(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        expert.env = SimpleNamespace(data=SimpleNamespace(qpos=[0.0]), grip_qadr=0)
        expert.pinch_contacts = Mock(side_effect=[False, True, False, True, True, True])
        complete = expert.close_monitor("bolt")

        readings = (0.0, -0.3, -0.3002, -0.3003, -0.3004, -0.3005, -0.3006, -0.3007)
        result = []
        for joint in readings:
            expert.env.data.qpos[0] = joint
            result.append(complete())
        self.assertEqual(result, [False] * 7 + [True])

    def test_expert_shortens_a_tray_grasp_after_measuring_the_gripper_joint(self):
        from policy.skills import Expert

        expert = Expert("bolt_to_tray", 0, False, False, max_steps=1200, headless=True)
        phases = []
        expert.record_command = lambda current, _delta, _grip: phases.append(current.phase)
        try:
            self.assertEqual(expert.run(0), "success")
            self.assertIn("close", phases)
            self.assertLess(phases.count("close"), 15)
        finally:
            expert.env.close()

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

    def test_expert_gate_aggregates_success_quality_and_all_phase_steps(self):
        from .expert_gate import report

        task = "bolt_to_tray"
        rows = [
            dict(task=task, seed=0, success=True, steps=200, quality=0.9, quality_limit="tray.pos",
                 score=97.0, stop=None, phases={"carry": 198, "settle": 2}),
            dict(task=task, seed=100, success=False, steps=2, quality=None, quality_limit=None,
                 score=0.0, stop={"term": "speed:tcp"}, phases={"hover": 2}),
        ]
        jobs = [(task, 0), (task, 100)]
        revisions = {"engine_commit": "f" * 40, "expert_commit": "e" * 40}
        summary = report(rows, jobs, revisions)
        self.assertEqual({key: summary[key] for key in revisions}, revisions)
        self.assertEqual(summary["tasks"][task], dict(repetitions=2, completed=1, mean_points=48.5,
                         mean_success_steps=200, mean_quality=0.9, quality_limit={"tray.pos": 1}, stops=1,
                         mean_phase_steps={"carry": 99.0, "hover": 1.0, "settle": 1.0}))
        self.assertIsNone(summary["public_seed_sets"][task]["100–115"]["mean_quality"])
        with self.assertRaisesRegex(ValueError, "do not match"):
            report(rows[:1], jobs, revisions)

    def test_expert_gate_reads_revision_from_imported_engine_bundle(self):
        from .expert_gate import engine_commit

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            engine = root / "practice" / "engine" / "rc_engine" / "__init__.py"
            engine.parent.mkdir(parents=True)
            engine.touch()
            (root / "PUBLISHED_FROM").write_text("b" * 40)
            marker = root / "practice" / "PUBLISHED_FROM"
            marker.write_text("a" * 40 + "\n")
            self.assertEqual(engine_commit(engine), "a" * 40)
            with self.assertRaisesRegex(ValueError, "does not match PUBLISHED_FROM"):
                engine_commit(engine, "b" * 40)
            marker.write_text("unknown")
            with self.assertRaisesRegex(ValueError, "Invalid engine commit"):
                engine_commit(engine)
            marker.unlink()
            (root / "PUBLISHED_FROM").unlink()
            self.assertEqual(engine_commit(engine), "unknown")
            self.assertEqual(engine_commit(engine, "b" * 40), "b" * 40)
            digest = "sha256:" + "c" * 64
            self.assertEqual(engine_commit(engine, digest), digest)

    def test_expert_gate_resumes_only_matching_revision_rows(self):
        from .expert_gate import matching_rows

        task = "bolt_to_tray"
        jobs = [(task, seed) for seed in range(5)]
        revisions = {"engine_commit": "a" * 40, "expert_commit": "b" * 40, "input_digest": "c" * 64}
        match = dict(task=task, seed=0, **revisions)
        rows = [
            match,
            dict(task=task, seed=1),
            dict(match, seed=2, expert_commit="d" * 40),
            dict(match, seed=3, engine_commit="e" * 40),
            dict(match, seed=4, input_digest="f" * 64),
        ]
        self.assertEqual(matching_rows(map(json.dumps, rows), jobs, revisions), ([match], {jobs[0]}))
        unknown = dict(revisions, engine_commit="unknown")
        self.assertEqual(matching_rows([json.dumps(dict(match, **{"engine_commit": "unknown"}))], jobs, unknown),
                         ([], set()))
        with self.assertRaisesRegex(ValueError, "does not match"):
            matching_rows(map(json.dumps, [match, match]), jobs, revisions)

    def test_expert_gate_ignores_git_head_of_enclosing_checkout(self):
        from unittest.mock import patch

        from . import expert_gate

        checkout = Path("/checkout")
        parent_commit, exported_commit = "a" * 40, "b" * 40
        with patch.object(expert_gate.subprocess, "check_output", return_value=f"{checkout}\n{parent_commit}\n"):
            with patch.object(expert_gate, "ROOT", checkout / "export"):
                self.assertEqual(expert_gate.expert_commit(exported_commit), exported_commit)
                with self.assertRaisesRegex(ValueError, "pass --expert-commit"):
                    expert_gate.expert_commit(None)
            with patch.object(expert_gate, "ROOT", checkout):
                self.assertEqual(expert_gate.expert_commit(None), parent_commit)
                with self.assertRaisesRegex(ValueError, "does not match Git HEAD"):
                    expert_gate.expert_commit(exported_commit)

    def test_expert_inserts_m24_bolt_with_decoys(self):
        from unittest.mock import patch

        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_m24_hole_decoy", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            with patch.object(expert, "go", wraps=expert.go) as go:
                self.assertEqual(expert.run(9001), "success")
            self.assertIsNone(expert.protective_stop)
            tilt = [call.kwargs["settle_steps"] for call in go.call_args_list if call.kwargs["label"] == "tilt"]
            self.assertGreater(len(tilt), 1)
            self.assertEqual(tilt, [2] * (len(tilt) - 1) + [3])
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
        expert.env._contact_parts.return_value = set()
        expert.raw = SimpleNamespace(gripper=0.4)
        expert.palm = Mock(return_value=(start, frame))
        expert.m = SimpleNamespace(jnt_range=np.tile([-2, 2], (6, 1)))
        expert.q_tgt = np.zeros(6)
        expert.steps = 0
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
            self.assertEqual([call.kwargs["settle_steps"] for call in expert.go.call_args_list], [2, 3])

            expert.go.reset_mock()
            expert.go.side_effect = lambda *args, **kwargs: setattr(expert.raw, "gripper", 0.7)
            self.assertFalse(expert.approach_washer_bore("bolt", target, above))
            expert.go.assert_called_once()

    def test_expert_blends_clear_bore_waypoints_but_settles_at_entry(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np

        from policy.skills import Expert

        expert = Expert.__new__(Expert)
        start, above, frame = np.zeros(3), np.array([0.15, 0, 0]), np.eye(3)
        expert.env = Mock()
        expert.env.part_pose.return_value = start, frame
        expert.env._contact_parts.return_value = set()
        expert.raw = SimpleNamespace(gripper=0.4)
        expert.palm = Mock(return_value=(start, frame))
        expert.m = SimpleNamespace(jnt_range=np.tile([-2, 2], (6, 1)))
        expert.q_tgt = np.zeros(6)
        expert.steps = 0
        expert.ikd = Mock()
        expert.forearm_wrist_geoms = Mock(return_value=(0, 1))
        expert.go = Mock()
        expert.ik = lambda q, p, r, *, iters: np.r_[p, 0.0, 0.0, 0.0]
        expert.fk = lambda q: (q[:3], frame)

        with patch("mujoco.mj_geomDistance", return_value=0.006):
            self.assertTrue(expert.approach_washer_bore("bolt", above, above))

        calls = expert.go.call_args_list
        np.testing.assert_allclose([call.args[0][0] for call in calls], [0.0, 0.03, 0.09, 0.12, 0.15])
        self.assertEqual([call.kwargs["settle_steps"] for call in calls], [2, 2, 2, 2, 3])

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

    def test_expert_aligns_a_modestly_off_axis_bolt_before_inserting_it(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_bolt_on_washer", 0, False, False, catalog=catalog, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9016), "success")
            self.assertIsNone(expert.protective_stop)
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

    def test_expert_centers_a_flat_nut_in_a_single_pocket(self):
        from tools.expert import Expert

        expert = Expert("bolt_and_nut_to_fixture", 0, False, False, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(11), "success")
            self.assertIsNone(expert.protective_stop)
            self.assertGreater(expert.env.hold_quality, 0.75)
        finally:
            expert.env.close()

    def test_expert_releases_a_washer_close_to_the_bolt_bearing_face(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_washer_on_standing_bolt", 0, False, False, catalog=catalog,
                        max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9030), "success")
            self.assertIsNone(expert.protective_stop)
            self.assertGreater(expert.env.hold_quality, 0.2)
        finally:
            expert.env.close()

    def test_expert_keeps_time_for_the_nut_when_bolt_retreat_stalls(self):
        from tools.expert import Expert

        expert = Expert("bolt_and_nut_to_fixture", 0, False, False, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(10), "success")
            self.assertIsNone(expert.protective_stop)
        finally:
            expert.env.close()

    def test_expert_releases_a_large_nut_without_shifting_it_off_center(self):
        from tools.expert import Expert

        expert = Expert("bolt_and_nut_to_fixture", 0, False, False, max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(15), "success")
            self.assertIsNone(expert.protective_stop)
            self.assertGreater(expert.env.hold_quality, 0.9)
        finally:
            expert.env.close()

    def test_expert_clears_the_table_before_tilting_a_lying_bolt_upright(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_bolt_standing_tray", 0, False, False, catalog=catalog,
                        max_steps=1200, headless=True)
        try:
            self.assertEqual(expert.run(9002), "success")
            self.assertIsNone(expert.protective_stop)
        finally:
            expert.env.close()

    def test_expert_shortens_the_standing_tray_final_lower_and_finishes_before_retreat(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        from tools.expert import Expert

        catalog = builtin_catalog()
        load_packs(PACK, catalog)
        expert = Expert("mock_bolt_standing_tray", 0, False, False, catalog=catalog,
                        max_steps=1200, headless=True)
        phases = []
        expert.record_command = lambda current, _delta, _grip: phases.append(current.phase)
        try:
            self.assertEqual(expert.run(9010), "success")
            self.assertEqual(phases.count("lower bolt"), 55)
            self.assertIn("release", phases)
            self.assertNotIn("back off", phases)
            self.assertNotIn("retreat", phases)
            self.assertIsNone(expert.protective_stop)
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
                            with self.assertRaisesRegex(ValueError, "requires all goal images"):
                                estimator.estimate({}, goal=True)
                            with self.assertRaisesRegex(ValueError, "requires all goal images"):
                                estimator.estimate({"goal": {}}, goal=True)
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


def point(x, y, z):
    from rc_engine import cell

    return float(x), float(y), float(z) - cell.BASE_Z


def observations(env, data):
    import re

    from policy.instruction_parser import PartObservation

    parts = []
    for name in (*[part.name for part in env.task.parts], *env.active_clutter):
        sku = env._parts[name].part.part_id
        match = re.fullmatch(r"(bolt|nut|washer)_m(\d+)(?:x(\d+))?", sku)
        kind, size, length = match.groups()
        parts.append(PartObservation(sku, kind, int(size), point(*env.part_pose(name, data)[0]),
                                     int(length) if length else None))
    return parts


def seat_observations(env):
    import re

    from policy.instruction_parser import SeatObservation

    return [SeatObservation(seat.seat_id, seat.kind,
                            int(size[1]) if (size := re.search(r"m(\d+)$", seat.seat_id)) else None,
                            point(*seat.xy, seat.floor_z if seat.kind == "tray" else seat.top_z))
            for seat in env.seats.values()]


def expected_steps(env):
    def sku(name):
        return env.task.part(name).part.part_id if name else ""

    return [(sku(g.part), g.seat, sku(g.on), g.pose) for g in env.task.goals]


class InstructionParserTest(unittest.TestCase):
    def setUp(self):
        from rc_engine.packs import load_packs
        from rc_engine.tasks import builtin_catalog

        self.catalog = builtin_catalog()
        load_packs(PACK, self.catalog)

    def environment(self, task):
        env = self.catalog.make(task)
        env.render = False
        env.configure_episode("three_view", 1200)
        self.addCleanup(env.close)
        return env

    def test_all_official_public_and_mock_phrasings(self):
        from rc_engine.tasks import variation

        from policy.instruction_parser import parse_instruction

        counts = {}
        for task in (*PUBLIC, *MOCK):
            env = self.environment(task)
            tested = set()
            for seed in (50200, 50201):
                env.reset(seed, {"profile": "public"})
                current = observations(env, env.data)
                seats = seat_observations(env)
                expected = expected_steps(env)
                scene = {p.name: (p.part, env.part_pose(p.name)[0][:2]) for p in env.task.parts}
                for entry in env.task.pool:
                    text, conditions = (entry, ()) if isinstance(entry, str) else (entry["text"], entry["when"])
                    if not variation.check_conditions(conditions, scene, env.seats["tray"].xy):
                        continue
                    with self.subTest(task=task, seed=seed, text=text):
                        plan = parse_instruction(text, current, seats)
                        self.assertEqual(parse_instruction(text, current, seats, require_complete=True), plan)
                        ordered = expected
                        if not env.task.ordered and len(expected) > 1:
                            ordered = sorted(expected, key=lambda item: text.lower().index(item[0].split("_")[0]))
                        self.assertEqual([(s.part_id, s.target_seat_id, s.on_part_id, s.pose) for s in plan],
                                         ordered)
                        self.assertFalse(any(step.used_goal for step in plan))
                        tested.add(text)
            counts[task] = len(tested)
        self.assertEqual(counts, {PUBLIC[0]: 16, PUBLIC[1]: 9, **dict.fromkeys(MOCK, 1)})

    def test_goal_pose_fallback_selects_moved_part_and_nearest_compatible_seat(self):
        from policy.instruction_parser import parse_instruction

        env = self.environment(PUBLIC[1])
        env.reset(50200, {"profile": "public"})
        current, goal = observations(env, env.data), observations(env, env._goal_data)
        seats = seat_observations(env)
        text = "Insert the bolt into a hole, then seat the nut in its matching pocket."
        plan = parse_instruction(text, current, seats, goal)
        self.assertEqual([step.pair for step in plan], [step[:2] for step in expected_steps(env)])
        self.assertEqual([s.used_goal for s in plan], [True, False])
        self.assertEqual([s.pair for s in parse_instruction(text, current, seats)], [expected_steps(env)[1][:2]])
        self.assertEqual(parse_instruction(text, current, seats, require_complete=True), [])

    def test_goal_fallback_does_not_override_explicit_size_or_move_unchanged_parts(self):
        from policy.instruction_parser import parse_instruction

        env = self.environment(PUBLIC[1])
        env.reset(50200, {"profile": "public"})
        current, goal = observations(env, env.data), observations(env, env._goal_data)
        seats = seat_observations(env)
        self.assertEqual(parse_instruction("Insert the M20 bolt into a hole.", current, seats, goal), [])
        self.assertEqual(parse_instruction("Insert the bolt into a hole.", current, seats, current), [])
        self.assertEqual(parse_instruction("Leave the smaller bolt alone.", current, seats, goal), [])
        self.assertEqual(parse_instruction("", current, seats, goal), [])

    def test_comparative_does_not_promote_the_only_detected_nut(self):
        from policy.instruction_parser import PartObservation, SeatObservation, parse_instruction

        small = PartObservation("nut_m24", "nut", 24, (0.7, -0.2, 0.))
        large = PartObservation("nut_m36", "nut", 36, (0.6, -0.2, 0.))
        seats = [SeatObservation(f"hex_m{size}", "hex_pocket", size, (0.5, 0., 0.))
                 for size in (24, 36)]
        text = "Seat the larger nut in its matching pocket before seating the smaller nut in its own pocket."
        self.assertEqual(parse_instruction(text, [small], seats), [])
        self.assertEqual(parse_instruction(text, [large], seats), [])
        self.assertEqual([step.pair for step in parse_instruction(text, [small, large], seats)],
                         [("nut_m36", "hex_m36"), ("nut_m24", "hex_m24")])
