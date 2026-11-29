from itertools import product
from unittest import TestCase

from .report import report
from .suite import ALIGN_GATE, CONFIRM


class TestReport(TestCase):
    def setUp(self):
        self.rows = [
            dict(task=t, seed=4, arm=a, gpu="L40S", base="base", max_steps=1200,
                 engine="pinned", image="judged", safety="measure", initial_state=t,
                 expected=[["nut", "tray", ""]], planned=[["nut", "tray", ""]], ordered=False,
                 instruction="move", success=True, end="success", steps=82, act_s=.51, score=91.,
                 quality=.9, peaks={"tcp_force_n": 163. if a == "pure" else 120.}, call_p95_ms=13.)
            for t, a in product(CONFIRM, ("pure", "rule", "learned"))]

    def test_counts_peak_even_if_completed(self):
        stats = report(self.rows, 4, 1, "confirm")["arms"]
        self.assertEqual(stats["pure"]["force_over_150"], len(CONFIRM))
        self.assertEqual(stats["learned"]["force_over_150"], 0)

    def test_rejects_mismatched_pairs(self):
        for key in ("safety", "initial_state", "engine", "image", "instruction", "max_steps", "ordered"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                report([{**self.rows[0], key: "different"}, *self.rows[1:]], 4, 1, "confirm")

    def test_rejects_missing_or_duplicate(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                report(rows, 4, 1, "confirm")

    def test_alignment_gate_requires_strict_pairs(self):
        rows = [dict(self.rows[0], task=t, arm=a, safety="enforce") for t, a in product(ALIGN_GATE, ("pure", "aligned"))]
        self.assertEqual(set(report(rows, 4, 1, "alignment")["pairs"]), {"pure:aligned"})
        with self.assertRaises(ValueError):
            report([dict(r, safety="measure") for r in rows], 4, 1, "alignment")
