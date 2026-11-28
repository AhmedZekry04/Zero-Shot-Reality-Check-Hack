from __future__ import annotations

import io
import json
import unittest

from .eval_diagnostics import LIFT_M, TargetTrace, episode_diagnostics, read_diagnostics


class DiagnosticMetricsTest(unittest.TestCase):
    def test_sustained_pickup_and_transport_drop(self):
        trace = TargetTrace()
        for _ in range(5):
            trace.sample(True, LIFT_M, False, False)
        self.assertTrue(trace.pickup_success)
        for _ in range(3):
            trace.sample(False, 0.0, False, False)
        self.assertTrue(trace.dropped)
        self.assertEqual(trace.report()["transport_retention"], 0.0)

    def test_trace_reports_no_pickup(self):
        lines = [
            json.dumps(["episode", 0, ["bolt_m30"], None]),
            json.dumps(["episode", 1, {"bolt_m30": [True, 0.021, False, False]}, None]),
        ]
        trace = read_diagnostics(io.StringIO("\n".join(lines)))
        result = episode_diagnostics(trace["episode"], {
            "end_reason": None,
            "failure_code": None,
            "success": False,
            "steps": 1,
        })
        self.assertEqual(result["failure_stage"], "no_pickup")
        self.assertFalse(result["targets"]["bolt_m30"]["placement_success"])

    def test_trace_reports_protective_stop_reason(self):
        lines = [
            json.dumps(["episode", 0, ["bolt_m30"], None]),
            json.dumps([
                "episode", 1, {"bolt_m30": [False, 0.0, False, False]},
                {"limit": "tcp_force", "value": 100.0, "step": 1},
            ]),
        ]
        trace = read_diagnostics(io.StringIO("\n".join(lines)))
        result = episode_diagnostics(trace["episode"], {
            "end_reason": "protective_stop",
            "failure_code": None,
            "success": False,
            "steps": 1,
        })
        self.assertEqual(result["failure_stage"], "protective_stop:tcp_force")
        self.assertEqual(result["protective_stop"]["limit"], "tcp_force")


if __name__ == "__main__":
    unittest.main()
