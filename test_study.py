"""Checks for distinct matches, changes hidden by totals and single-row rejection."""
from copy import deepcopy
import unittest

from methods import scoring, rows
from verify import read


class StudyTests(unittest.TestCase):
    def test_one_label_cannot_be_counted_twice(self):
        self.assertEqual(scoring.greedy([[0], [0]]), 1)
        self.assertEqual(scoring.max_matches([[0], [0]]), 1)

    def test_assignment_and_greedy_are_different(self):
        self.assertEqual(scoring.greedy([[0, 1], [0]]), 1)
        self.assertEqual(scoring.max_matches([[0, 1], [0]]), 2)

    def test_matching_choice_does_not_change_reported_counts(self):
        for row in read("review"):
            for boxes in (row["fast"], row["fused"],
                          row["fused"] if row["route"] else row["relaxed"]):
                self.assertEqual(scoring.greedy(boxes), scoring.max_matches(boxes))

    def test_eligible_cases_have_no_competing_links(self):
        for row in read("pairs"):
            if row["eligible"]:
                self.assertLessEqual(len(row["links"]), 1)
                for pair in row["links"]:
                    self.assertEqual(scoring.max_matches([row["boxes"][i] for i in pair]), 2)

    def test_invalid_link(self):
        with self.assertRaises(ValueError):
            scoring.pairs([dict(n=1, labels=2, initial=1, boxes=[[0]], eligible=True, links=[[0, 0]])])

    def test_a_false_link_can_leave_alerts_unchanged(self):
        r = scoring.pairs([dict(n=1, labels=0, initial=2, boxes=[[], []],
                                eligible=False, links=[[0, 1]])])
        self.assertEqual((r["new_alerts"], r["wrong"], r["negative_links"]), (0, 1, 1))

    def test_changes_in_both_directions(self):
        r = scoring.review([dict(n=1, labels=1, route=True, fast=fast, relaxed=fast, fused=fused)
                            for fast, fused in [([[0]], []), ([], [[0]])]])
        self.assertEqual(r["fast_alerts"], r["review_alerts"])
        self.assertEqual((r["positive_gain"], r["positive_loss"]), (1, 1))

    def test_bypass_uses_the_selective_cutoff(self):
        r = scoring.review([dict(n=1, labels=1, route=False, fast=[], relaxed=[[0]], fused=[])])
        self.assertEqual((r["fast_hits"], r["review_hits"], r["routed"]), (0, 1, 0))

    def test_isolated_row_does_not_split(self):
        parent = next(p for p in read("proposals") if rows.qualifies(p))
        self.assertEqual(rows.group([parent])[0], [])
        self.assertEqual(rows.group([parent, deepcopy(parent)])[0], [])

    def test_order_does_not_change_the_example(self):
        data = read("proposals")
        self.assertEqual(rows.original_pixels(rows.group(data[::-1])[0]), read("candidates"))

    def test_absent_seams_do_not_split(self):
        data = [dict(p, seam=None) for p in read("proposals")]
        parents, hidden, remaining = rows.group(data)
        self.assertEqual((len(parents), len(hidden), len(remaining)), (0, 0, len(data)))


if __name__ == "__main__":
    unittest.main()
