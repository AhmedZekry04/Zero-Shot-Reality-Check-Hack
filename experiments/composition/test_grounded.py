from unittest import TestCase
from unittest.mock import patch

from policy.assembly import AssemblyPlanner
from policy.grounded import GroundedPlanner
from policy.instruction_parser import PartObservation, PlanStep, SeatObservation


class TestSelector(TestCase):
    def setUp(self):
        self.plan = object.__new__(GroundedPlanner)
        self.plan.low, self.plan.high = .15, .85
        self.parts = [PartObservation(f"nut_m{size}", "nut", size, (0,0,0)) for size in (16,24,36)]
        self.seats = [SeatObservation("tray", "tray", None, (0,0,0))]
        self.orig = PlanStep("nut_m24", "tray")
        self.text = "Put the nut that is not the M24 in the tray."

    def run_plan(self, old, scores):
        self.plan.changed = lambda p: scores[p.size_mm]
        with patch.object(AssemblyPlanner, "_plan", return_value=old):
            return self.plan._plan(self.text, self.parts, self.seats)

    def test_confident_switch(self):
        result, = self.run_plan([self.orig], {16:1.,24:.04,36:.95})
        self.assertEqual((result.part_id, result.used_goal), ("nut_m36", True))

    def test_uncertain_or_missing_view_abstains(self):
        for scores in [{24:None,36:.99},{24:.03,36:None},{24:.40,36:.95},{24:.05,36:.64}]:
            self.assertEqual(self.run_plan([self.orig], scores), [self.orig])

    def test_preserve_explicit_pose(self):
        old = [PlanStep("nut_m24", "tray", pose="standing")]
        self.assertEqual(self.run_plan(old, {}), old)

    def test_visual_vote_cannot_override_explicit_size(self):
        self.text = "Put the M24 nut in the tray."
        self.assertEqual(self.run_plan([self.orig], {24:.02,36:.99}), [self.orig])

    def test_conservative_empty_plan(self):
        self.assertEqual(self.run_plan([], {24:.05,36:.95})[0].part_id, "nut_m36")
        self.assertEqual(self.run_plan([], {24:None,36:.95}), [])
        self.text = "Do not put either nut in the tray. Leave them alone."
        self.assertEqual(self.run_plan([], {}), [])
