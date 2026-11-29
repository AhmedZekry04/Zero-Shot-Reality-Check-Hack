import unittest

from infra.paired_report import compare


class PairedReportTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(task="bolt", seed=s, weights=arm, entry="policy:Policy", gpu="L4", env="",
                 success=ok, quality=.9 if ok else None, steps=200 if ok else 1200,
                 score=90 if ok else 2, end_reason="success" if ok else "step_limit")
            for s in (9000, 9001) for arm in ("pure", "trained") for ok in [s == 9000 or arm == "trained"]
        ]

    def report(self, rows):
        return compare(rows, ["bolt"], [9000, 9001], "pure", "trained")

    def test_paired_score(self):
        r = self.report(self.rows)
        self.assertEqual(r["delta_points"], 44)
        self.assertEqual(r["rescues"], 1)
        self.assertEqual(r["tasks"]["all"]["pure"]["steps"], 200)

    def test_invalid_matrix(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1],
                     self.rows[1:] + [{**self.rows[0], "gpu": "T4"}],
                     self.rows[1:] + [{**self.rows[0], "error": "no weights"}]):
            with self.subTest(), self.assertRaises(ValueError):
                self.report(rows)


if __name__ == "__main__":
    unittest.main()
