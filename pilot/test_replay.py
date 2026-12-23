"""Small synthetic checks, with no real conveyor data or model inference."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import replay

HERE = Path(__file__).resolve().parent


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lock = self.root / "frozen.json"
        self.fit = SimpleNamespace(csv=HERE / "synthetic_calibration.csv", tonnes="2",
                                   budget="0.5", sample=2, seed=19, out=self.lock)
        self.run_b = SimpleNamespace(csv=HERE / "synthetic_holdout.csv", tonnes="2",
                                     lock=self.lock, out=self.root / "holdout")

    def test_two_shifts(self):
        a = replay.freeze(self.fit)
        self.assertEqual([p["cutoff"] for p in a["policies"].values()], [.7, .65])
        self.assertEqual(a["allowed_false_alerts"], 1)
        b = replay.score(self.run_b)
        self.assertEqual(json.loads((self.run_b.out / "summary.json").read_text()), b)
        fast, review = b["policies"].values()
        self.assertEqual(fast["alerts_by_label"], dict(positive=2, negative=2, unknown=1))
        self.assertEqual(review["alerts_by_label"], dict(positive=3, negative=1, unknown=1))
        self.assertEqual((fast["budget_status"], review["budget_status"]), ("exceeded", "uncertain"))
        self.assertEqual((review["false_per_tonne_min"], review["false_per_tonne_max"]), (.5, 1))
        self.assertEqual((review["missed_deadlines"], review["late_above_cutoff"]), (3, 2))
        self.assertEqual((review["latency_p95_ms"], review["queue_p95_ms"]), (65, 35))
        self.assertEqual(b["paired_timely_alerts"]["positive"],
                         dict(both=1, neither=1, fast_only=1, review_only=2))
        self.assertEqual(b["observed_removals"]["positive"], dict(yes=2, no=1, unknown=2))
        with (self.run_b.out / "paired.csv").open() as f:
            states = {r["item_id"]: r for r in csv.DictReader(f)}
        self.assertEqual(states["B1"]["fast"], "alert")  # exactly on deadline and cutoff
        self.assertEqual(states["B3"]["review"], "late")  # includes 35 ms wait
        self.assertEqual(states["B11"]["review"], "timeout")
        with (self.run_b.out / "silent_audit.csv").open() as f:
            audit = list(csv.reader(f))
        self.assertEqual(audit[0], ["shift_id", "item_id"])
        self.assertEqual(len({r[1] for r in audit[1:]}), 2)
        self.assertTrue({r[1] for r in audit[1:]} <= {"B4", "B10", "B11", "B12"})
        self.assertEqual(b["silent_audit"]["eligible"], 4)
        with self.assertRaises(FileExistsError):
            replay.score(self.run_b)

    def test_unknown_budget_and_ties(self):
        def cut(labels, scores, allowance):
            rows = {i: {"label": y, "fast": (s, True, 1, 0)}
                    for i, (y, s) in enumerate(zip(labels, scores))}
            return replay.calibrate(rows, "fast", allowance)
        self.assertIsNone(cut(["unknown", "positive"], [.9, .8], 0))
        self.assertIsNone(cut(["positive", "negative"], [.8, .8], 0))
        self.assertEqual(cut(["positive", "negative"], [.8, .8], 1), .8)
        self.assertEqual(replay.state((1., True, 1, 0), None), "silent")
        self.assertEqual(replay.amount("0.29") * replay.amount("100"), 29)

    def test_reject_bad_inputs(self):
        replay.freeze(self.fit)
        with self.assertRaises(FileExistsError):
            replay.freeze(self.fit)
        text = self.run_b.csv.read_text()
        self.run_b.csv = self.root / "invalid.csv"
        for before, after in [("SYNTHETIC-B", "SYNTHETIC-A"), ("B1,", "A1,"),
                              ("B1,", "B2,"), ("0.70,50,20", "0.70,50,51"),
                              ("0.70,50,20", "nan,50,20"), ("0.70,50,20", ",50,20"),
                              ("positive", "unconfirmed"), ("0,50,0.70", "0,0,0.70")]:
            with self.subTest(after=after):
                self.run_b.csv.write_text(text.replace(before, after))
                with self.assertRaises(ValueError):
                    replay.score(self.run_b)
                self.assertFalse(self.run_b.out.exists())


if __name__ == "__main__":
    unittest.main()
