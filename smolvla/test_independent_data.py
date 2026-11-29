import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq

from smolvla import revised_pilot
from smolvla.data import GOAL_KEYS, LIVE_KEYS, SIZE
from smolvla.final_data import MANIFEST, read_json, sha256
from smolvla.independent_data import FIRST_SEED, MAX_EPISODE_STEPS, command, export, merge_exports, screen, tasks


class IndependentDataTest(unittest.TestCase):
    def test_injected_grasp_records_the_gripper_used_by_preview(self):
        from smolvla.rl_ground_zero_expert import Expert

        raw = SimpleNamespace(joint_pos=np.zeros(6), gripper=1.)
        held = False
        previews = []
        env = SimpleNamespace(render=False, enforce_safety_stop=True, protective_stop=None,
                              target=np.zeros(6), reset=lambda: raw, step=lambda _: SimpleNamespace(obs=raw),
                              task=SimpleNamespace(task_id="pilot_v2_grasp_recovery"),
                              episode=SimpleNamespace(room="office"),
                              part_pose=lambda _: (np.array([0., 0., .1 if held else 0.]), None))
        expert = SimpleNamespace(env=env, raw=raw, insert_hole=lambda: None, record_command=None,
                                 score=100., instruction="Pick.", box_preview=True, record=False, motion=None)
        def preview(dq, grip):
            previews.append((dq.copy(), grip))
            return dq * grip, None
        expert.safe_step = preview
        expert.advance = lambda dq, grip: env.step(command([*dq, grip]))
        expert.go = lambda xy, z, rot, grip, **kw: Expert.step(expert, np.full(6, .01), grip, False)
        def grasp(_):
            nonlocal held
            expert.go([0., 0.], 0., None, 0., label="close")
            held = len(previews) == 2
            return held
        def run(_):
            for _ in range(2):
                expert._grasp_part("bolt")
            return "success"
        expert._grasp_part, expert.run = grasp, run
        outcome, trace = screen(expert, 1, revised=True)
        self.assertEqual(outcome, "success")
        self.assertEqual([grip for _, grip in previews], [1., 0.])
        np.testing.assert_array_equal(trace["clean_intended_action"], trace["submitted"])

    def test_alignment_recovery_uses_only_the_injected_attempt(self):
        for first_error, expected in ((0.007, "completed_without_verified_recovery"), (0.003, "success")):
            with self.subTest(first_error=first_error):
                raw = SimpleNamespace(joint_pos=np.zeros(6), gripper=0.0)
                env = SimpleNamespace(render=False, enforce_safety_stop=True, protective_stop=None,
                                      target=np.zeros(6), reset=lambda: raw, step=lambda _: SimpleNamespace(obs=raw),
                                      task=SimpleNamespace(task_id="pilot_v2_alignment_recovery"),
                                      episode=SimpleNamespace(room="office"), seats={"bore": SimpleNamespace(xy=[0., 0.])})
                expert = SimpleNamespace(env=env, raw=raw, _grasp_part=lambda: None, record_command=None,
                                         score=100., instruction="Insert.")
                errors = iter((0.012, first_error, 0.001))
                env.bolt_points = lambda _: {"tip": [next(errors), 0., 0.]}
                expert.go = lambda *args, **kwargs: None
                def insert(*args):
                    for label in ("over hole", "align bolt"):
                        expert.go([0., 0.], 0., None, 0., label=label)
                    return False
                def run(_):
                    for _ in range(2):
                        expert.insert_hole("bolt", SimpleNamespace(seat="bore"))
                    expert.record_command(expert, np.zeros(6), 0.)
                    env.step(command(np.zeros(7)))
                    return "success"
                expert.insert_hole, expert.run = insert, run
                result, trace = screen(expert, 1, revised=True)
                self.assertEqual(result, expected)
                self.assertEqual(trace["alignment_errors_m"], (0.012, first_error))

    def test_revised_pilot_pins_unchanged_expert_and_two_hundred_episodes(self):
        self.assertEqual(sha256(Path(revised_pilot.__file__).with_name("rl_ground_zero_expert.py")),
                         revised_pilot.EXPERT_SHA256)
        self.assertEqual(sum(revised_pilot.QUOTAS.values()), 200)
        self.assertEqual(revised_pilot.QUOTAS.keys(), revised_pilot.tasks().keys())

    def test_export_retains_independent_command_and_state_fields(self):
        from lerobot.datasets import LeRobotDataset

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
            with patch.object(LeRobotDataset, "create", wraps=LeRobotDataset.create) as create:
                report = export([path], output, "pilot-volume:/test/lerobot", ())
            self.assertGreaterEqual(create.call_args.kwargs["encoder_queue_maxsize"], MAX_EPISODE_STEPS)
            self.assertEqual((report["frames"], report["episodes"], report["task_counts"]), (2, 1, {task: 1}))
            rows = pq.read_table(output / "data").to_pydict()
            np.testing.assert_array_equal(rows["action"], rows["submitted_action"])
            np.testing.assert_allclose(rows["target_before"], before)
            np.testing.assert_allclose(rows["target_after"], before + submitted[:, :6])
            np.testing.assert_allclose(rows["observation.state"], state)
            np.testing.assert_allclose(rows["measured_after"], state[:, :6] + 0.01)
            self.assertTrue(all((output / "videos" / key).is_dir() for key in LIVE_KEYS + GOAL_KEYS))

    def test_feedback_export_and_loader_keep_intent_separate_from_executed_actions(self):
        from lerobot.datasets import LeRobotDataset

        from smolvla.data import FPS, REPO_ID
        from smolvla.train import collate, query_indices

        task = "pilot_m24_bolt_tray"
        submitted = np.zeros((10, 7), dtype=np.float32)
        submitted[:, 6] = 1
        intent = submitted.copy()
        intent[:, 0] = np.arange(len(intent)) / 1000
        states = np.zeros((10, 6), dtype=np.float32)
        image = np.zeros((SIZE, SIZE, 9), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            paths = [root / f"{seed}.npz" for seed in (FIRST_SEED, FIRST_SEED + 1)]
            for seed, path in enumerate(paths, FIRST_SEED):
                np.savez(path, source_task=task, seed=seed, submitted=submitted, adapter_intent=intent,
                         feedback_prefix=8, state=submitted, target_before=states, target_after=states,
                         measured_after=states, images=np.repeat(image[None], len(intent), axis=0),
                         goals=image, instruction=tasks()[task]["instructions"][0], room="office", score=100.0)
            output = root / "dataset"
            report = export(paths, output, "pilot-volume:/test/lerobot", (), feedback_prefix=8)
            self.assertEqual(report["feedback_prefix"], 8)
            rows = pq.read_table(output / "data").to_pydict()
            np.testing.assert_array_equal(rows["action"], rows["submitted_action"])
            np.testing.assert_array_equal(rows["adapter_intent"], np.tile(intent, (2, 1)))
            data = LeRobotDataset(REPO_ID, root=output, video_backend="pyav", return_uint8=True,
                                  delta_timestamps={"adapter_intent": [i / FPS for i in range(8)]})
            indices = query_indices(data.meta.episodes, 8)
            self.assertEqual(indices, [0, 8, 10, 18])
            batch = collate([data[i] for i in indices], action_key="adapter_intent")
            np.testing.assert_array_equal(batch["action"][0], intent[:8])
            np.testing.assert_array_equal(batch["action"][1, :2], intent[8:])
            self.assertTrue(batch["action_is_pad"][1, 2:].all())

    def test_merge_validated_shards_without_reencoding(self):
        tasks_by_id = revised_pilot.tasks()
        selected = ["pilot_v2_bolt_tray", "pilot_v2_grasp_recovery"]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            shards = []
            for i, task in enumerate(selected):
                raw = root / f"{i}.npz"
                frames = 2 + i
                goal = np.zeros((SIZE, SIZE, 9), dtype=np.uint8)
                action = np.zeros((frames, 7), dtype=np.float32)
                action[:, 6] = i
                joints = np.zeros((frames, 6), dtype=np.float32)
                np.savez_compressed(raw, source_task=task, seed=revised_pilot.FIRST_SEED + i,
                                    submitted=action, clean_intended_action=np.zeros_like(action),
                                    state=np.zeros_like(action),
                                    target_before=joints, target_after=joints, measured_after=joints,
                                    images=np.repeat(goal[None], frames, axis=0), goals=goal,
                                    instruction=tasks_by_id[task]["instructions"][0], room="office", score=100.0,
                                    grasp_recovered=bool(i), alignment_recovered=False)
                output = root / f"shard-{i}"
                shards.append((output, export([raw], output, f"pilot-volume:/shard-{i}", (), revised=True)))
            merged = root / "merged"
            quotas = dict.fromkeys(selected, 1)
            with patch.object(revised_pilot, "QUOTAS", quotas):
                report = merge_exports(shards, merged, "pilot-volume:/merged", ())
            self.assertEqual((report["episodes"], report["frames"], report["task_counts"]), (2, 5, quotas))
            self.assertEqual(read_json(merged / MANIFEST)["generation"]["replay_verified"], 2)
            self.assertEqual(read_json(merged / MANIFEST)["generation"]["records"][1]["legacy_grasp_gripper_repairs"], 3)
            rows = pq.read_table(merged / "data").to_pydict()
            np.testing.assert_array_equal(rows["clean_intended_action"], rows["submitted_action"])
            for camera in LIVE_KEYS + GOAL_KEYS:
                source = [sha256(path) for shard, _ in shards for path in (shard / "videos" / camera).rglob("*.mp4")]
                result = [sha256(path) for path in (merged / "videos" / camera).rglob("*.mp4")]
                self.assertCountEqual(result, source)


if __name__ == "__main__":
    unittest.main()
