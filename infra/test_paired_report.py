import unittest

from infra.paired_report import compare, compare_environments


class PairedReportTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(task="bolt", seed=s, weights=arm, entry="policy:Policy", gpu="L4", env="", max_steps=1200,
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
                     self.rows[1:] + [{**self.rows[0], "max_steps": 600}],
                     self.rows[1:] + [{k: v for k, v in self.rows[0].items() if k != "max_steps"}],
                     self.rows[1:] + [{**self.rows[0], "gpu": "T4"}],
                     self.rows[1:] + [{**self.rows[0], "error": "no weights"}]):
            with self.subTest(), self.assertRaises(ValueError):
                self.report(rows)

    def test_multi_setting_matrix(self):
        rows = self.rows + [{**r, "env": "ZS_EXPERIMENT=1"} for r in self.rows]
        args = (["bolt"], [9000, 9001], "pure", "trained", ["", "ZS_EXPERIMENT=1"])
        results = compare_environments(rows, *args)["environments"]
        self.assertEqual(set(results), {"", "ZS_EXPERIMENT=1"})
        self.assertEqual(results[""], results["ZS_EXPERIMENT=1"])
        with self.assertRaises(ValueError):
            compare_environments(rows[1:], *args)
        with self.assertRaises(ValueError):
            compare_environments(self.rows, *args)


if __name__ == "__main__":
    unittest.main()
