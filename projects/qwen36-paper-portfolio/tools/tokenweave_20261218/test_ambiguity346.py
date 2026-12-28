import unittest
from unittest.mock import patch

import ambiguity346 as probe
import pair186


def row(text, first=None, last=None, finish="stop"):
    # Synthetic key B. The actual options come from both historical readers.
    rec = dict(ordinal=1, request="hash", text=text, finish=finish, missing=first is None,
               correct=first == "B", last=None if last is None else last == "B")
    return dict(rec, **pair186.describe(text, rec))


class ConflictSensitivity(unittest.TestCase):
    def test_both_wrong_different_letters(self):
        a = row("A\nC", "A", "C")
        b = row("C", "C", "C")
        counts = probe.inspect([a], [b])
        self.assertEqual(counts["A_both_wrong"], 1)
        self.assertEqual(counts["original"], 0)
        self.assertEqual(counts["score_disagreement"], 0)
        self.assertEqual(counts["withheld"], 1)

    def test_equal_response_cannot_lose_or_set_denominator(self):
        a = row("A\nB", "A", "B")
        counts = probe.inspect([a], [a])
        self.assertEqual(counts["A_last_correct"], 1)
        self.assertEqual(counts["A_confirmed"], 0)
        self.assertEqual(counts["withheld"], 0)
        self.assertEqual(counts["changed_conflict_pairs"], 0)

    def test_contradiction_can_hide_loss(self):
        a = row("B", "B", "B")
        b = row("C\nB", "C", "B")
        counts = probe.inspect([a], [b])
        self.assertEqual(counts["B_conflicts"], 1)
        self.assertEqual(counts["B_both_wrong"], 0)
        self.assertEqual(counts["original"], 0)
        self.assertEqual(counts["score_disagreement"], 1)
        self.assertEqual(counts["withheld"], 1)

    def test_preserve_original_unresolved_and_wins(self):
        a = row("B", "B", "B")
        b = row("C", "C", "C")
        c = row("Reasoning\nB", finish="length")
        counts = probe.inspect([a, b, b, c], [c, a, c, a])
        self.assertEqual(counts["original"], 2)
        self.assertEqual(counts["withheld"], 2)

    def test_exactly_one_percent_fails(self):
        a = row("B", "B", "B")
        b = row("C\nB", "C", "B")
        c = row("A\nB", "A", "B")
        counts = probe.inspect([a]*100+[c], [a]*99+[b, c])
        old = dict(count=101, last_correct=[101, 101], last_observed_losses=0,
                   further_possible_losses=0)
        result = probe.report(counts, old)
        self.assertEqual(result["confirmed_correct"], [100, 99])
        self.assertEqual(result["gross_upper_pct"], 1)
        self.assertFalse(result["gross_upper_below_one_percent"])
        with self.assertRaises(ValueError):
            probe.report(counts, dict(old, further_possible_losses=1))

    def test_bad_input_and_conflict_rejected(self):
        a = row("A\nC", "A", "C")
        for b in (dict(a, request="another"), dict(a, conflict=False), dict(a, ordinal=2)):
            with self.assertRaises(ValueError):
                probe.inspect([a], [b])
        with self.assertRaises(ValueError):
            probe.inspect([a], [])

    def test_skip_legacy_B_then_accept_supplement(self):
        a = row("B", "B", "B")
        b = row("A", "A", "A")
        old = dict(count=1, last_correct=[1, 1], last_observed_losses=0,
                   further_possible_losses=0)

        def fake(job):
            for k in (32, 64):
                for arm, rec, stage in [("A", a, 170), ("B", b, 170), ("A", a, 170), ("B", a, 200)]:
                    score = dict(rows=[rec], wheel=pair186.WHEEL if stage == 200 else None)
                    pair186._extract(job, None, k, 13, arm, score, stage)
            return dict(profiles={"32": old, "64": old}, original_review="test")

        with patch.object(probe, "STAGES", (13,)), patch.object(
                pair186, "_extract", lambda *args: args[-2]["rows"]), patch.object(
                probe.sensitivity339, "audit", fake):
            result = probe.audit(None)
        self.assertTrue(result["diagnostic_only"])
        for profile in result["profiles"].values():
            self.assertEqual(profile["count"], 1)
            self.assertEqual(profile["upper"], 0)


if __name__ == "__main__":
    unittest.main()
