import unittest

from policy.assembly import AssemblyPlanner
from policy.instruction_parser import PartObservation, SeatObservation
from policy.repair import RepairPlanner

INV = [PartObservation("bolt_m24x70", "bolt", 24, (0, 0, 0), 70),
       PartObservation("nut_m30", "nut", 30, (1, 0, 0)),
       PartObservation("washer_m33", "washer", 33, (2, 0, 0))]
SEATS = [SeatObservation("tray", "tray", None, (0, 0, 1)),
         SeatObservation("bore_m24", "hole_vertical", 24, (0, 1, 0)),
         SeatObservation("hex_m30", "hex_pocket", 30, (1, 1, 0))]


class RepairTest(unittest.TestCase):
    def setUp(self):
        self.plan = object.__new__(RepairPlanner)._plan
        self.orig = object.__new__(AssemblyPlanner)._plan

    def test_never_overrules_complete_plans(self):
        for t in ("Move the nut to the tray, after which put the bolt in the hole.",
                  "Please, before placing the bolt in its hole, seat the nut in its pocket.",
                  "Put the nut in the tray, but only once the bolt is in its hole."):
            o = self.orig(t, INV, SEATS)
            self.assertEqual(len(o), 2)
            self.assertEqual(self.plan(t, INV, SEATS), o)

    def test_missing_step(self):
        t = "Before covering the M24 hole with the washer, put the nut in the tray."
        self.assertEqual([s.pair for s in self.plan(t, INV, SEATS)],
                         [("nut_m30", "tray"), ("washer_m33", "bore_m24")])

    def test_simple_exclusion(self):
        t = "Transfer just one bolt to the bin: any bolt except the M30."
        parts = [*INV, PartObservation("bolt_m30x100", "bolt", 30, (0, 1, 0), 100)]
        self.assertEqual([s.pair for s in self.plan(t, parts, SEATS)], [("bolt_m24x70", "tray")])
        for text in ("Do not " + t.lower(), t[:-1] + " unless it is on its side.",
                     t.replace("just one bolt", "one standing bolt")):
            self.assertEqual(self.plan(text, parts, SEATS), self.orig(text, parts, SEATS))

    def test_unknown_seat_and_ambiguous_parts(self):
        t = "Before covering the M24 hole with the washer, put the nut in the tray."
        for parts, seats in ((INV, SEATS[:1]), ([*INV, PartObservation("nut_m24", "nut", 24, (0, 1, 0))], SEATS)):
            self.assertEqual(self.plan(t, parts, seats), self.orig(t, parts, seats))
