"""Exact risk thresholds on synthetic observations only."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_transfer_risk import score
    from switch_trial import digest
finally:
    sys.path.pop(0)


def row(i, state, ns, bad, day=None):
    day = day or i
    return dict(
        id=f"exp-202611{day:02d}-item{i}",
        checkpoint_sha256=digest(state),
        date=f"2026-11-{day:02d}",
        card_ns=ns,
        unsafe_or_unprofitable=bad,
    )


class RiskScore(unittest.TestCase):
    def test_support_counts_states_and_days_separately(self):
        for rows, states, days in (
            ([], 0, 0),
            ([row(i, "A", 10, True) for i in range(1, 4)], 1, 3),
            ([row(i, s, 10, True) for i, s in enumerate("ABA", 1)], 2, 3),
            ([row(i, s, 10, True, 1) for i, s in enumerate("ABC", 1)], 3, 1),
        ):
            result = score(rows)
            self.assertEqual(result["status"], "insufficient_history")
            self.assertEqual((result["checkpoints"], result["days"]), (states, days))
            self.assertCountEqual(result["prior_ids"], [r["id"] for r in rows])
            if not rows:
                self.assertIsNone(result["cost_share"])
            if states < 2:
                self.assertIsNone(result["min_leave_one_out_share"])

    def test_leave_out_the_entire_checkpoint_not_one_run(self):
        rows = [row(1, "A", 40, True), row(2, "A", 60, True)]
        rows += [row(3, "B", 1, False), row(4, "C", 1, False)]
        result = score(rows)
        self.assertEqual(result["status"], "concentrated")
        self.assertEqual(result["checkpoints"], 3)
        self.assertEqual(result["min_leave_one_out_share"], 0)
        self.assertEqual(result["cost_share"], 100 / 102)

    def test_one_card_ns_decides_both_strict_majorities(self):
        big = 10**18
        for delta in (-1, 0, 1):
            # The displayed ratios all round to one half in binary64.
            rows = [row(1, "A", big - 1, True), row(2, "B", 1, True)]
            total = score(rows + [row(3, "C", big - delta, False)])
            self.assertEqual(total["cost_share"], 0.5)
            self.assertEqual(total["status"], "concentrated" if delta > 0 else "below_threshold")
            rows = [row(1, "A", big + 1, True), row(2, "B", big + delta, True)]
            minimum = score(rows + [row(3, "C", big, False)])
            self.assertEqual(minimum["min_leave_one_out_share"], 0.5)
            self.assertEqual(minimum["status"], "high_risk" if delta > 0 else "concentrated")

    def test_exhaustive_small_costs_against_removing_each_state(self):
        def share(pairs):
            return Fraction(sum(ns for ns, bad in pairs if bad), sum(ns for ns, _ in pairs))

        for pairs in product(tuple(product((1, 3), (False, True))), repeat=4):
            rows = [row(i, s, *p, day=1 + i // 3) for i, (s, p) in enumerate(zip("AABC", pairs), 1)]
            overall = share(pairs)
            least = min(share([p for s, p in zip("AABC", pairs) if s != k]) for k in "ABC")
            status = "below_threshold"
            if overall > Fraction(1, 2):
                status = "high_risk" if least > Fraction(1, 2) else "concentrated"
            result = score(rows)
            self.assertEqual(result["status"], status, pairs)
            self.assertEqual(result["card_ns"], sum(ns for ns, _ in pairs))
            self.assertEqual(result["negative_card_ns"], sum(ns for ns, bad in pairs if bad))
            self.assertEqual(result["cost_share"], float(overall))
            self.assertEqual(result["min_leave_one_out_share"], float(least))

    def test_invalid_identity_charge_or_label_cannot_enter_support(self):
        a = row(1, "A", 5, True)
        with self.assertRaises(ValueError):
            score([a, dict(row(2, "B", 2, False), id=a["id"])])
        for ns in (0, -1, True, 1.0):
            with self.assertRaises(ValueError):
                score([dict(a, card_ns=ns)])
        with self.assertRaises(ValueError):
            score([dict(a, unsafe_or_unprofitable=1)])
        with self.assertRaises(ValueError):
            score([dict(a, checkpoint_sha256="unknown")])
        del a["checkpoint_sha256"]
        with self.assertRaises(ValueError):
            score([a])


if __name__ == "__main__":
    unittest.main()
