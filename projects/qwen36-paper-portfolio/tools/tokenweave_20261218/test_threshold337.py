"""Regression tests for the pinned, read-only S337 delivery check."""
import unittest
from unittest.mock import patch

import threshold337 as t


class TestThreshold337(unittest.TestCase):
    def test_strict_relative_threshold_not_points(self):
        # One lost answer out of 100 originally correct is 1%, even over 10,000 questions.
        self.assertFalse(t.accuracy(100, 99, 10000)["below_one_percent"])
        self.assertFalse(t.accuracy(99, 98, 10000)["below_one_percent"])
        self.assertTrue(t.accuracy(101, 100, 10000)["below_one_percent"])
        self.assertTrue(t.accuracy(100, 101, 101)["below_one_percent"])

    def test_integer_threshold_not_rounded(self):
        a = 10**20
        self.assertFalse(t.accuracy(a, a - a // 100, a)["below_one_percent"])
        self.assertTrue(t.accuracy(a, a - a // 100 + 1, a)["below_one_percent"])

    def test_reject_undefined_or_invalid_counts(self):
        for args in [(0, 0, 10), (1, 2, 1), (10, -1, 10), (True, 1, 2), (10, 9.0, 10)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                t.accuracy(*args)

    def test_archived_evidence_and_disagreements(self):
        result = t.audit()
        self.assertTrue(result["delivery_pass"])
        self.assertFalse(result["free_token_lossless"])
        self.assertFalse(result["no_item_regression"])
        for k, gain, matched, dropped in (("32", 11.57, 71, 5), ("64", 15.50, 14, 2)):
            row = result["profiles"][k]
            self.assertEqual(len(row["round_gain_pct"]), 3)
            self.assertAlmostEqual(row["median_improvement_pct"]["output_tok_s"], gain, places=2)
            self.assertEqual((row["free_exact_requests"], row["same_schedule_exact"]), (matched, 96))
            self.assertEqual(len(row["tasks"]["MMLU"]["lost"]), dropped)
            self.assertTrue(all(x["below_one_percent"] for x in row["tasks"].values()))

    def reject_modified(self, name, mutate):
        read = t.read

        def edited(root, key):
            doc = read(root, key)
            if name == key:
                mutate(doc)
            return doc

        with patch.object(t, "read", edited), self.assertRaises(ValueError):
            t.audit()

    def test_reject_mixed_wheel(self):
        self.reject_modified(t.FORMAL32, lambda x: x["q32"]["pairs"][2][1].update(wheel="other"))
        self.reject_modified(t.QA, lambda x: x["quality"].update(wheel="other"))

    def test_reject_duplicate_service(self):
        self.reject_modified(t.FORMAL, lambda x: x["q64"]["pairs"][1][0].update(
            owner=x["q64"]["pairs"][0][0]["owner"]))

    def test_reject_partial_or_modified_scores(self):
        self.reject_modified(t.QA, lambda x: x["quality"]["profiles"]["32"]["free"].pop("HumanEval"))
        self.reject_modified(t.QA, lambda x: x["quality"]["profiles"]["64"]["free"]["MMLU"].update(
            lost=[1, 2]))

    def test_reject_wrong_review_receipt(self):
        self.reject_modified(t.FORMAL, lambda x: x["receipts"][1].update(hash="wrong"))


if __name__ == "__main__":
    unittest.main()
