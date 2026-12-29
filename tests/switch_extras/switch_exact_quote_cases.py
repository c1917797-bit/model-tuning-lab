"""Reconcile screen admission and verified synthetic clocks to the last card nanosecond."""

from fractions import Fraction
import json
import math
import sys
import unittest
from unittest.mock import patch

import switch_joint_cases as fx
import switch_screen_usage_cases as clocks
import switch_visual_tokens_cases as grids

with patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path]):
    import switch_screen_budget as budget
    import switch_screen_risk as risk
    import switch_screen_usage as usage
    import switch_traffic as traffic

NS = 10**9


class ExactQuote(unittest.TestCase):
    def setUp(self):
        self.f = fx.Decisions()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        paths = patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)

    def _last(self, price, terminal):
        # Isolate a frozen terminal envelope. The GP and screen receipts use
        # the ordinary selector, arm verifier and measured usage calculator.
        f = self.f
        f.case["space"] = {k: [v] for k, v in f.case["baseline"].items()}
        f.case["space"]["prefill_chunk"] = [128, 192, 640, 1024, 4096]
        f.case.update(price=price, rewrite_reserves_sha256=fx.digest(["price test", terminal]))
        f.policy.update(
            case_sha256=fx.digest(f.case), adaptive_gp=True, budget=3, objective=fx.rank.EFFICIENCY
        )
        space = fx.switch_space.enumerate_space(f.case)
        items = fx.rank.prepare(f.case, space, f.profile, f.policy, root=f.root)
        for item in items.values():
            item["rewrite_reserve"] = dict(total_ns=terminal)
        rows, seen = [], set()

        def select():
            return fx.rank.select(f.case, items, f.profile, f.policy, rows)

        for scale in (1.3, 1.12):
            req = select()["request"]
            rec = f.simulate(req, (scale, scale))
            row = fx.evidence.verify(f.case, f.policy, req, rec, seen)
            self.assertFalse(row["screening_pass"] or row["hard_failures"])
            row["screen_usage"] = usage.assess(f.case, req, rec, items[req["candidate"]])
            rows.append(row)
        return select(), rows, items

    def test_integer_rates_cannot_round_a_fractional_nanosecond_down(self):
        price = dict(prefill_tps=1019, decode_tps=713, setup_s=1, card_seconds=1428.150382563)
        expected = math.ceil(32 * NS * (Fraction(5632, 1019) + Fraction(784, 713) + 2))
        self.assertEqual(expected, 276_050_127_522)
        step, rows, items = self._last(price, 600 * NS)
        self.assertEqual(step["action"], "budget_review")
        self.assertNotIn("request", step)
        self.assertEqual(step["screen_budget"]["screen_charges_ns"], [expected] * 2)
        self.assertEqual(step["screen_budget"]["remaining_ns"], expected + 600 * NS - 3)
        legacy = 32 * (4096 / 1019 + 16 / 713 + 3 * (512 / 1019 + 256 / 713) + 2)
        self.assertEqual(usage.ceil_ns(legacy), expected - 1)

    def test_exact_quote_survives_lossy_display_and_stale_charges_are_rejected(self):
        price = dict(prefill_tps=1083, decode_tps=236, setup_s=1, card_seconds=1610.150711301)
        expected = 336_716_903_768
        step, rows, items = self._last(price, 600 * NS)
        self.assertEqual(step["action"], "budget_review")
        candidate = items[rows[-1]["candidate"]]
        self.assertEqual(candidate["screen_quote_ns"], expected)
        self.assertEqual(usage.ceil_ns(candidate["card_seconds"]), expected - 1)
        # A quantile must use this same denominator and the exact paid numerator.
        paid = dict(charged_ns=[expected, expected + 1])
        model = risk.Forecasts(9000, items, rows, paid)
        forecast = model.estimate(candidate)
        self.assertEqual(forecast["quoted_ns"], expected)
        self.assertEqual(forecast["reserve_ns"], expected + 1)
        rows[-1]["screen_usage"]["quoted_ns"] -= 1
        with self.assertRaises(ValueError):
            budget.Budget(self.f.case, items, rows)
        with self.assertRaises(ValueError):
            risk.Forecasts(9000, items, rows, paid)

    def test_decimal_setup_allows_exact_fit_but_one_more_validation_ns_does_not(self):
        price = dict(prefill_tps=10000, decode_tps=1000, setup_s=0.1, card_seconds=748.5312)
        step, _, _ = self._last(price, 600 * NS)
        self.assertEqual(step["screen_budget"]["screen_charges_ns"], [49_510_400_000] * 2)
        self.assertEqual((step["action"], step["method"]), ("screen", "one"))
        self.assertEqual(step["rewrite_validation"]["available_ns"], 600 * NS)
        winner = step["ranking"][0]
        self.assertAlmostEqual(winner["expected_card_seconds"], 49.5104 + 600 * winner["one"])
        refused, _, _ = self._last(price, 600 * NS + 1)
        self.assertEqual(refused["action"], "budget_review")
        self.assertNotIn("request", refused)

    def test_joint_arrivals_vision_and_draft_work_round_only_the_combined_quote(self):
        case = grids.fixture()
        case.update(
            speculation={},
            baseline=dict(tp=2, dp=1, pp=1, mtp=1),
            price=dict(
                prefill_tps=37,
                decode_tps=13,
                setup_s=0.0123456789,
                card_seconds=1000,
                draft_tps=17,
                vision_patches_per_s=41,
                reprofile_s=0.0000000001,
            ),
        )
        cfg = dict(tp=1, dp=2, pp=2, mtp=2)
        case["traffic"] = [
            dict(
                workload_sha256=fx.digest(w),
                concurrency=len(times),
                cache_hit_rate=0.75,
                arrivals_ms=times,
            )
            for w, times in zip(case["workloads"], ([0, 0.1, 0.3], [0, 0.5]))
        ]
        # Five concurrent requests include two visual requests of 64 patches.
        # Charge four rounds, one shared arrival window and only one reprofile.
        seconds = (
            4
            * 6
            * (
                Fraction(160, 37)
                + Fraction(20, 13)
                + Fraction(128, 41)
                + Fraction("0.0123456789")
                + Fraction("0.0005")
            )
            + 4 * 5 * 3 * Fraction(2 * 1 + 4 * 2, 17)
            + 4 * Fraction("0.0000000001")
        )
        expected = math.ceil(seconds * NS)
        quote = traffic.quote(case, cfg, 3)
        self.assertEqual(quote, dict(card_seconds=float(seconds), screen_quote_ns=expected))
        self.assertEqual(json.loads(json.dumps(quote)), quote)
        self.assertEqual(traffic.quote_ns(case, cfg, 3), expected)
        self.assertEqual(usage.quote_ns(quote), expected)
        self.assertEqual(traffic.cost(case, cfg, 3), float(seconds))
        for key in ("draft_tps", "vision_patches_per_s", "decode_tps"):
            broken = dict(case, price={**case["price"], key: False})
            with self.assertRaises(ValueError):
                traffic.quote_ns(broken, cfg, 3)

    def test_no_price_legacy_seconds_and_implausible_integer_overrides(self):
        case = dict(self.f.case, price=None)
        self.assertEqual(traffic.quote(case, case["baseline"], 3), {"card_seconds": None})
        self.assertIsNone(traffic.quote_ns(case, case["baseline"], 3))
        self.assertIsNone(traffic.cost(case, case["baseline"], 3))
        self.assertEqual(usage.quote_ns({"card_seconds": 1.0000000001}), NS + 1)
        for charge in (0, -1, True, None, 1.25, 1, NS - 1, NS + 2):
            with self.subTest(charge=charge), self.assertRaises(ValueError):
                usage.quote_ns(dict(card_seconds=1.0, screen_quote_ns=charge))
        for seconds in (None, 0, False, float("nan"), float("inf")):
            with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                usage.quote_ns(dict(card_seconds=seconds, screen_quote_ns=1))

    def test_priced_arrival_receipt_matches_legacy_scalar_if_exact(self):
        f, req, rec = clocks._arrivals()
        fx.evidence.verify(f.case, f.policy, req, rec, set())
        quote = traffic.quote(f.case, req["treatment"], f.policy["repeats"])
        old = usage.assess(f.case, req, rec, quote["card_seconds"])
        self.assertEqual(old, usage.assess(f.case, req, rec, quote))
        with self.assertRaises(ValueError):
            usage.assess(f.case, req, rec, dict(quote, screen_quote_ns=1))


if __name__ == "__main__":
    unittest.main()
