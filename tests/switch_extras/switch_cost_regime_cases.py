"""Causal screening-cost comparisons on synthetic integer settlements only."""

from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_screen_risk as risk
    from switch_trial import digest


def build(charges, *, failed=None, bp=8000, quotes=None, groups=None):
    rows, items = [], {}
    for i, _ in enumerate(charges):
        quote = quotes[i] if quotes else 3
        items[i] = dict(
            settings=dict(tp=groups[i] if groups else 1, prefill_chunk=i + 1),
            card_seconds=quote / 10**9,
        )
        rows.append(dict(candidate=i, screen_usage=dict(quoted_ns=quote, charged_ns=quote)))
    settlement = dict(charged_ns=charges)
    if failed is not None:
        settlement["reprofile_failed_ns"] = failed
    return risk.Forecasts(bp, items, rows, settlement)


ITEM = dict(settings=dict(tp=1, prefill_chunk=99), card_seconds=5e-9)


def replay(history, paid, *, failure=0):
    # The committed benchmark leaves exactly five card ns for this screen.
    step = dict(
        request=dict(step=len(history), candidate="target"),
        screen_budget=dict(remaining_ns=12),
        rewrite_validation=dict(total_ns=7),
    )
    estimate = build(history).shadow(ITEM)
    row = risk.compare(step, estimate, paid, failure_ns=failure)
    return risk.report([row], 8000, False)


class Regime(unittest.TestCase):
    def test_isolated_peak_and_real_risk_of_dismissing_first_high_charge(self):
        normal = replay([3000, 3], 5)
        self.assertEqual(normal["risk"]["would_defer_affordable"], 1)
        self.assertEqual(normal["risk"]["mean_pinball_ns"], 999)
        self.assertEqual(normal["regime"]["would_defer_affordable"], 0)
        self.assertEqual(normal["regime"]["mean_pinball_ns"], 0)
        self.assertEqual(normal["rows"][0]["regime_basis"], "peak_capped")
        # A genuine increase may begin with a single expensive observation.
        surprise = replay([3, 3000], 5000)
        self.assertEqual(surprise["regime"]["admitted_shortfalls"], 1)
        self.assertEqual(surprise["regime"]["mean_pinball_ns"], 3996)
        self.assertEqual(surprise["risk"]["admitted_shortfalls"], 0)
        self.assertEqual(build([3000, 3, 3000]).estimate(ITEM, regime=True)["reserve_ns"], 5000)

    def test_recent_consecutive_charges_vs_same_order_statistic(self):
        prices = [3] * 12 + [9, 9]
        current = replay(prices, 15)
        stale = replay(prices[::-1], 15)
        self.assertEqual(current["risk"], stale["risk"])
        self.assertEqual(current["fixed"]["admitted_shortfalls"], 1)
        self.assertEqual(current["risk"]["admitted_shortfalls"], 1)
        self.assertEqual(current["regime"]["admitted_shortfalls"], 0)
        self.assertEqual(current["rows"][0]["regime_basis"], "recent_pair")
        self.assertEqual(current["rows"][0]["regime_reserve_ns"], 15)
        self.assertEqual(stale["rows"][0]["regime_reserve_ns"], 5)
        # Earlier large leases in another TP context cannot support a price increase.
        isolated = build(prices, groups=[1] * 12 + [2, 1]).estimate(ITEM, regime=True)
        self.assertEqual(isolated["matched"], 13)
        self.assertEqual(isolated["reserve_ns"], 5)

    def test_round_once_after_ratio_order_and_recent_floor(self):
        huge = 2**60 + 1
        prices = [3] * 12 + [huge, 2 * huge + 1]
        model = build(prices, quotes=[3] * 13 + [6])
        forecast = model.estimate(ITEM, regime=True)
        self.assertEqual(forecast["reserve_ns"], math.ceil(Fraction(5 * huge, 3)))
        self.assertNotEqual(forecast["reserve_ns"], math.ceil(5 * huge / 3))
        # A larger payment with a proportionally larger quote is not a spike.
        scaled = build([4, 8], quotes=[3, 6]).estimate(ITEM, regime=True)
        self.assertEqual(scaled["regime_basis"], "unchanged")
        self.assertEqual(scaled["reserve_ns"], 7)

    def test_failed_reprofiles_count_in_affordability_only(self):
        before = build([3, 3])
        after = build([3000, 3000], failed=[2997, 2997])
        self.assertEqual(before.shadow(ITEM), after.shadow(ITEM))
        clean, failed = replay([3000, 3], 5), replay([3000, 3], 5, failure=1)
        self.assertEqual(failed["failure_ns"], 1)
        self.assertEqual(failed["total_paid_ns"], 6)
        self.assertEqual(failed["rows"][0]["paid_ns"], 5)
        self.assertEqual(failed["risk"]["would_defer_affordable"], 0)
        self.assertEqual(failed["regime"]["admitted_shortfalls"], 1)
        for key in ("fixed", "risk", "regime"):
            for name in (
                "underestimates",
                "underestimated_ns",
                "overreserved_ns",
                "mean_pinball_ns",
            ):
                self.assertEqual(clean[key][name], failed[key][name])
        for loss in ([], [1, 2], [-1], [True], [2]):
            with self.subTest(failed=loss), self.assertRaises(ValueError):
                build([4], failed=loss)
        for invalid in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                replay([3, 3], 5, failure=invalid)

    def test_shadow_never_changes_the_pinned_choice_or_uses_its_charge(self):
        model = build([3000, 3])
        for enabled in (False, True):
            active = model.estimate(ITEM, regime=enabled)
            step = dict(
                request={"step": 2, "candidate": "target", risk.PIN: digest(active)},
                screen_budget=dict(remaining_ns=6000),
                rewrite_validation=dict(total_ns=7),
            )
            estimates = model.shadow(ITEM, regime=enabled)
            a, b = [risk.compare(step, estimates, p) for p in (5, 5000)]
            for key in ("reserve_ns", "regime_reserve_ns", "matched", "regime_basis"):
                self.assertEqual(a[key], b[key])
            self.assertEqual((a["reserve_ns"], a["regime_reserve_ns"]), (5000, 5))
            audit = risk.report([a], 8000, enabled=True, regime=enabled)
            self.assertIs(audit["regime_enabled"], enabled)
            with self.assertRaisesRegex(ValueError, "different cost forecast"):
                risk.compare(step, model.shadow(ITEM, regime=not enabled), 5)

    def test_cold_start_legacy_fields_and_explicit_opt_in(self):
        self.assertFalse(risk.regime_enabled({}))
        self.assertFalse(risk.regime_enabled({risk.REGIME: False}))
        self.assertTrue(risk.regime_enabled({risk.REGIME: True, risk.KEY: 8000}))
        for policy in (
            {risk.REGIME: True},
            {risk.REGIME: 1, risk.KEY: 8000},
            {risk.REGIME: True, risk.KEY: 0},
        ):
            with self.assertRaises(ValueError):
                risk.regime_enabled(policy)
        for history in ([], [3000]):
            model = build(history)
            original = model.estimate(ITEM)
            self.assertEqual(
                set(original),
                set(
                    "context_sha256 quantile_bp matched rank maximum_fallback quoted_ns reserve_ns".split()
                ),
            )
            self.assertEqual(
                original["reserve_ns"], model.estimate(ITEM, regime=True)["reserve_ns"]
            )
        self.assertIsNone(risk.report([], 8000, False)["regime"]["mean_pinball_ns"])


if __name__ == "__main__":
    unittest.main()
