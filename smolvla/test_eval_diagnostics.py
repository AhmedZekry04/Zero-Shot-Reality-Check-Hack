import io
import json
import unittest
from types import SimpleNamespace as NS

from smolvla.eval_diagnostics import (
    TargetTrace, episode_diagnostics, evaluation_prefix, read_diagnostics, require_protective_stop,
    require_tray_feedback, target_samples,
)


def episode(**fields):
    return {"steps": 1, "end_reason": "step_limit", "failure_code": None, "success": False, **fields}


class EvalDiagnosticsTest(unittest.TestCase):
    def test_evaluation_preserves_non_default_feedback_checkpoint_prefix(self):
        self.assertEqual(evaluation_prefix({"prefix": 4, "feedback_prefix": 4}, 8), 4)
        self.assertEqual(evaluation_prefix({"prefix": 4}, 8), 8)
        self.assertEqual(evaluation_prefix({"prefix": 4}, 0), 4)
        self.assertEqual(evaluation_prefix({}, 0), 8)

    def test_scoring_requires_enforced_engine_protective_stops(self):
        require_protective_stop({"safety_stop": "enforce"})
        for build in (None, {}, {"safety_stop": "measure"}):
            with self.assertRaisesRegex(ValueError, "requires engine protective stops"):
                require_protective_stop(build)

    def test_hybrid_scoring_requires_feedback_checkpoint(self):
        for settings in ({}, {"prefix": 8, "feedback_prefix": 0}):
            require_tray_feedback(settings, False)
            with self.assertRaisesRegex(ValueError, "requires a feedback checkpoint"):
                require_tray_feedback(settings, True)
        require_tray_feedback({"prefix": 4, "feedback_prefix": 4}, True)

    def test_sustained_pickup_requires_bilateral_contact_and_five_consecutive_lifted_steps(self):
        trace = TargetTrace()
        trace.sample(False, 0.07, False, False)
        self.assertFalse(trace.grasp_success)
        for _ in range(4):
            trace.sample(True, 0.02, False, False)
        trace.sample(True, 0.019, False, False)
        for _ in range(4):
            trace.sample(True, 0.02, False, False)
        self.assertTrue(trace.grasp_success)
        self.assertFalse(trace.pickup_success)
        trace.sample(True, 0.02, False, False)
        self.assertTrue(trace.pickup_success)
        self.assertEqual(trace.max_lift_m, 0.07)
        self.assertIsNone(trace.report()["transport_retention"])

    def test_retention_stops_at_goal_release_and_placement_is_final(self):
        trace = TargetTrace()
        for _ in range(6):
            trace.sample(True, 0.03, False, False)
        trace.sample(False, 0.02, False, False)
        trace.sample(False, 0.01, True, False)
        trace.sample(False, 0.0, True, True)
        self.assertTrue(trace.placement_success)
        self.assertFalse(trace.dropped)
        self.assertEqual(trace.report()["transport_retention"], 0.5)
        trace.sample(False, 0.0, False, False)
        self.assertFalse(trace.placement_success)
        self.assertEqual(trace.transport_steps, 2)

    def test_failure_stages_and_official_outcomes(self):
        target = TargetTrace()
        trace = (1, {"bolt": target})
        self.assertEqual(episode_diagnostics(trace, episode())["failure_stage"], "no_grasp")
        target.sample(True, 0.01, False, False)
        self.assertEqual(episode_diagnostics(trace, episode())["failure_stage"], "no_pickup")
        for _ in range(5):
            target.sample(True, 0.03, False, False)
        self.assertEqual(episode_diagnostics(trace, episode())["failure_stage"], "misplaced")
        for _ in range(3):
            target.sample(False, 0.0, False, False)
        self.assertEqual(episode_diagnostics(trace, episode())["failure_stage"], "dropped")
        stopped = episode(end_reason="protective_stop", protective_stop={"limit": "speed:tcp"})
        self.assertEqual(episode_diagnostics(trace, stopped)["failure_stage"], "protective_stop:speed:tcp")
        self.assertEqual(episode_diagnostics(trace, episode(failure_code="policy_timeout"))["failure_stage"],
                         "timeout")
        self.assertEqual(episode_diagnostics(trace, episode(end_reason="act_budget_exceeded"))["failure_stage"],
                         "timeout")
        self.assertTrue(episode_diagnostics(trace, episode(success=True))["full_task_completion"])
        target.sample(False, 0.0, True, True)
        report = episode_diagnostics(trace, episode())
        self.assertEqual(report["failure_stage"], "timeout")
        self.assertFalse(report["full_task_completion"])
        self.assertIsNone(episode_diagnostics(None, episode(steps=0))["targets"])

    def test_trace_keys_separate_warmup_and_repetitions_and_reject_gaps(self):
        resets = [["warmup", 0, ["nut"]], ["rep", 0, ["nut"]]]
        sample = {"nut": [True, 0.03, False, False]}
        stream = io.StringIO("\n".join(map(json.dumps, resets + [["rep", 1, sample]])))
        traces = read_diagnostics(stream)
        self.assertEqual(traces["warmup"][0], 0)
        self.assertTrue(traces["rep"][1]["nut"].grasp_success)
        stream = io.StringIO("\n".join(map(json.dumps, resets + [["rep", 2, sample]])))
        with self.assertRaisesRegex(ValueError, "incomplete diagnostic trace"):
            read_diagnostics(stream)

    def test_engine_adapter_uses_two_pads_on_same_target_and_official_goal_state(self):
        goals = [NS(goal=NS(part=name), pose_ok=True, released=True, met=True) for name in ("bolt", "nut")]
        goals[0].released = goals[0].met = False
        contacts = [NS(geom1=1, geom2=10), NS(geom1=10, geom2=2), NS(geom1=11, geom2=2)]
        env = NS(data=NS(contact=contacts, ncon=3, xpos={(3, 2): 0.5, (4, 2): 0.1}),
                 _geom_part={10: "bolt", 11: "nut"}, part_body={"bolt": 3, "nut": 4},
                 last_eval=NS(goals=goals))
        self.assertEqual(target_samples(env, {1: 1, 2: 2}, {"bolt": 0.25, "nut": 0.1}),
                         {"bolt": [True, 0.25, False, False], "nut": [False, 0.0, True, True]})
