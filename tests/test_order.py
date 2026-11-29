import unittest
from unittest.mock import Mock

from policy.assembly import AssemblyPlanner
from policy.instruction_parser import PlanStep
from policy.precedence import OrderPlanner


B,N = PlanStep("bolt_m24x70","bore_m24"), PlanStep("nut_m30","tray")


class TestOrder(unittest.TestCase):
    def setUp(self):
        self.p=object.__new__(OrderPlanner)
        self.b=object.__new__(AssemblyPlanner)
        self.p.classifier=Mock()

    def test_unknown_dependencies_do_not_change(self):
        for text,steps in (("Place the washer onto the bolt, then move the nut.",[B,N]),
                           ("Fit the bolt if the nut is ready.",[B,N]),
                           ("Put the bolt in the hole.",[B]),
                           ("Put the bolt in the hole and the nut in the tray.",[B,PlanStep("nut_m30","tray",pose="standing")])):
            obs={"instruction":text}
            self.assertEqual(self.b._schedule(obs,steps),self.p._schedule(obs,steps))
        self.p.classifier.predict.assert_not_called()

    def test_neutral_and_legacy_public_preserve_baseline(self):
        for obs in ({"instruction":"Put the bolt in the hole and the nut in the tray, in any order."},
                    {"instruction":"Put the bolt in the hole then put the nut in the tray.",
                     "task_id":"bolt_and_nut_to_fixture"}):
            self.assertEqual(self.b._schedule(obs,[B,N]),self.p._schedule(obs,[B,N]))
        self.p.classifier.predict.assert_not_called()

    def test_classifier_can_only_permute(self):
        t={"instruction":"Put the nut in the tray; insert the bolt in its hole. Deal with the latter earlier."}
        for vote,expected in ((0,[N,B]),(1,[B,N]),(2,[N,B]),(None,[N,B])):
            self.p.classifier.predict.return_value=vote
            self.assertEqual(self.p._schedule(t,[N,B]),expected)

    def test_plain_base_is_unchanged(self):
        for obs,w in (({"instruction":"Put the bolt in its hole and the nut in the tray."},[N,B]),
                      ({"instruction":"Put the bolt in its hole then put the nut in the tray."},[B,N])):
            self.assertEqual(self.b._schedule(obs,[B,N]),w)

    def test_guarded_abstention_preserves_actual_schedule(self):
        self.p.preserve_on_abstain=True
        obs={"instruction":"Put the bolt into the bore and move the nut to the tray."}
        for vote in (None,2):
            self.p.classifier.predict.return_value=vote
            self.assertEqual(self.p._schedule(obs,[B,N]),[N,B])
