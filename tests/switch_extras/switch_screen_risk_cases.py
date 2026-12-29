"""Prequential screen fee tests. Only synthetic local callbacks and the frozen input file."""

from copy import deepcopy
from fractions import Fraction
import math
import unittest

import switch_screen_prefix_cases as fx

paid, digest, NS = fx.paid, fx.digest, fx.NS
risk = paid.rank.risk


class UpperReserve(unittest.TestCase):
    @staticmethod
    def model(history, bp=8000):
        cfg = dict(tp=2, dp=2, pp=1, graph=True, mtp=0, gdn="native", batch=8, concurrency=4)
        items = {}
        rows = []
        for i, charge in enumerate(history):
            items[i] = dict(settings=dict(cfg, prefill_chunk=i), card_seconds=3 / NS)
            rows.append(dict(candidate=i, screen_usage=dict(quoted_ns=3, charged_ns=3)))
        return risk.Forecasts(bp, items, rows, dict(charged_ns=history)), dict(
            settings=cfg, card_seconds=5 / NS
        )

    def test_integer_order_statistic_and_cold_start(self):
        for bp in (5000, 8000, 10000):
            for history in ([], [4], [3, 4], [12, 7, 5, 4, 9, 3, 7, 6, 6]):
                model, item = self.model(history, bp)
                est = model.estimate(item)
                k = math.ceil(Fraction((len(history) + 1) * bp, 10000))
                expected = sorted(history)[min(k, len(history)) - 1] if history else 3
                self.assertEqual(est["reserve_ns"], math.ceil(Fraction(5 * expected, 3)))
                self.assertEqual(est["maximum_fallback"], bool(history and k > len(history)))
        for invalid in [True, False, 0, 1.2, 10001, "8000", None]:
            with self.assertRaises(ValueError):
                self.model([3], invalid)

    def test_higher_total_spend_is_not_itself_a_training_signal(self):
        model, item = self.model([9, 9])
        self.assertEqual(model.estimate(item)["reserve_ns"], 15)
        for k, v in dict(
            tp=4,
            dp=1,
            pp=2,
            graph=False,
            mtp=1,
            gdn="plugin",
            operator_sha256=digest("patch"),
            prefix_cache=True,
            batch=1,
            concurrency=8,
        ).items():
            with self.subTest(field=k):
                other = dict(item, settings=dict(item["settings"], **{k: v}))
                self.assertEqual(model.estimate(other)["matched"], 0)
                self.assertEqual(model.estimate(other)["reserve_ns"], 5)

    def test_one_outlier_can_defer_an_affordable_screen_and_lose_on_error(self):
        model, item = self.model([3000, 3])
        record = risk.compare(
            dict(
                request=dict(step=2, candidate="A"),
                screen_budget=dict(remaining_ns=12),
                rewrite_validation=dict(total_ns=7),
            ),
            model.estimate(item),
            5,
        )
        audit = risk.report([record], 8000, False)
        self.assertEqual(audit["risk"]["would_defer_affordable"], 1)
        self.assertEqual(audit["fixed"]["mean_pinball_ns"], 0)
        self.assertEqual(audit["risk"]["mean_pinball_ns"], 999)
        self.assertIsNone(risk.report([], 8000, False)["risk"]["mean_pinball_ns"])


class PaidChoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = paid.RewriteBudget
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        cls.unit = base()
        cls.unit.setUp()
        cls.addClassCleanup(cls.unit.doCleanups)
        cls.f = fx.make(cls.unit)
        cls.empty = fx.allocation(cls.unit.book)
        cls.f.case[fx.prefix.PIN] = digest(cls.empty["header"])
        cls.f.policy.update(case_sha256=digest(cls.f.case))

    def replay(self, policy, src, rows, **kw):
        f = self.f
        return paid.rank.plan(
            f.case,
            f.space,
            f.profile,
            policy,
            rows,
            root=f.root,
            rewrite_reserves=self.unit.book,
            screen_allocation=src,
            screen_allocation_sha256=digest(src),
            **kw,
        )

    def pair(self, active):
        src = deepcopy(self.empty)
        history = []
        policy = dict(self.f.policy)
        if active:
            policy[risk.KEY] = 8000
        start = 1
        for _ in range(2):
            step = self.replay(policy, src, history)["decision"]
            raw = self.f.simulate(step["request"], (1.15, 1.3))
            lease = fx.close(self.unit.plan, self.f, step, raw, start=start, extra=10 * NS)
            src["leases"].append(lease)
            history.append(raw)
            start = lease["end_ns"] + 10
        step = self.replay(policy, src, history)["decision"]
        fixed = step["screen_budget"]["screen_charges_ns"][0]
        self.assertEqual(step["method"], "two")
        self.assertEqual(fixed, 87040000000)
        # One reviewed interruption makes the remaining shared budget just
        # four card nanoseconds above the fixed first choice and its validation.
        fee = step["screen_budget"]["remaining_ns"] - 231108606932768 - fixed - 4
        src["screen_failures"].append(fx.interrupt(step["request"], start, fee))
        retry = self.replay(policy, src, history)["decision"]
        raw = self.f.simulate(retry["request"])
        src["leases"].append(
            fx.close(
                self.unit.plan,
                self.f,
                retry,
                raw,
                start=src["screen_failures"][-1]["reviewed_ns"] + 1,
                extra=10 * NS,
            )
        )
        history.append(raw)
        audit = {}
        result = self.replay(policy, src, history, screen_cost_audit_bp=8000, _cost_audit=audit)
        return retry, result, audit, (policy, src, history)

    def test_same_prefix_different_decision_and_unchanged_shadow(self):
        fixed, failed, shadow, inputs = self.pair(False)
        riskier, passed, score, other = self.pair(True)
        self.assertEqual(
            fixed["screen_budget"]["remaining_ns"], riskier["screen_budget"]["remaining_ns"]
        )
        self.assertEqual(fixed["screen_budget"]["settlement"]["charged_ns"], [97040000000] * 2)
        self.assertEqual(
            [r["candidate"] for r in failed["requests"][:2]],
            [r["candidate"] for r in passed["requests"][:2]],
        )
        self.assertEqual(
            (fixed["method"], fixed["request"]["treatment"]["prefill_chunk"]), ("two", 2048)
        )
        self.assertEqual(
            (riskier["method"], riskier["request"]["treatment"]["prefill_chunk"]), ("one", 4096)
        )
        self.assertEqual(riskier["screen_cost_risk"]["newly_excluded"], 1)
        self.assertEqual(failed["decision"]["action"], "budget_review")
        self.assertEqual(failed["decision"]["rewrite_validation"]["deficit_ns"], 10 * NS - 4)
        self.assertEqual(passed["decision"]["action"], "screening_pass")
        self.assertEqual(passed["decision"]["rewrite_validation"]["deficit_ns"], 0)
        self.assertEqual(self.replay(*inputs), failed)
        self.assertEqual(shadow["fixed"]["admitted_shortfalls"], 1)
        self.assertEqual(shadow["risk"]["would_defer"], 1)
        self.assertEqual(shadow["risk"]["admitted_shortfalls"], 0)
        for a in (shadow, score):
            self.assertEqual(a["fixed"]["underestimated_ns"], 30 * NS)
            self.assertEqual(a["risk"]["underestimated_ns"], 10 * NS)
            self.assertEqual([r["matched"] for r in a["rows"]], [0, 1, 2])
        self.assertFalse(shadow["enabled"])
        self.assertTrue(score["enabled"])
        self.assertEqual(
            riskier["request"][risk.PIN], digest(riskier["ranking"][0]["screen_cost_forecast"])
        )
        # An alternative quantile cannot take over an already committed policy.
        with self.assertRaisesRegex(ValueError, "matching policy"):
            self.replay(*other, screen_cost_audit_bp=9000, _cost_audit={})
        # Change only the last lease: previous predictions and claims must stay frozen.
        policy, src, history = other
        src["leases"][-1]["end_ns"] += 1
        rerun = {}
        revised = self.replay(policy, src, history, _cost_audit=rerun)
        self.assertEqual(revised["requests"], passed["requests"])
        self.assertEqual(rerun["rows"][:-1], score["rows"][:-1])
        self.assertEqual(rerun["rows"][-1]["reserve_ns"], score["rows"][-1]["reserve_ns"])
        self.assertEqual(rerun["rows"][-1]["paid_ns"], score["rows"][-1]["paid_ns"] + 4)

    def test_efficiency_reserves_and_real_debit_are_separate(self):
        self.check_efficiency(False, 97040000000)

    def test_isolated_overrun_does_not_change_paid_cost_when_regime_is_enabled(self):
        self.check_efficiency(True, 87040000000)

    def check_efficiency(self, regime, estimate):
        src = deepcopy(self.empty)
        history = []
        policy = dict(self.f.policy, objective=paid.rank.EFFICIENCY, screen_cost_quantile_bp=8000)
        if regime:
            policy[risk.REGIME] = True
        start = 1
        for delta in (10 * NS, 0):
            step = self.replay(policy, src, history)["decision"]
            raw = self.f.simulate(step["request"], (1.15, 1.3))
            lease = fx.close(self.unit.plan, self.f, step, raw, start=start, extra=delta)
            src["leases"].append(lease)
            history.append(raw)
            start = lease["end_ns"] + 10
        audit = {}
        step = self.replay(policy, src, history, _cost_audit=audit)["decision"]
        self.assertEqual(audit["regime_enabled"], regime)
        self.assertEqual(audit["regime"]["observations"], 2)
        forecast = step["ranking"][0]["screen_cost_forecast"]
        self.assertEqual(step["request"][risk.PIN], digest(forecast))
        if regime:
            self.assertEqual(forecast["regime_basis"], "peak_capped")
            self.assertEqual(forecast["quantile_reserve_ns"], 97040000000)
        self.assertEqual(step["screen_budget"]["spent_ns"], 174080000000)
        self.assertEqual(step["screen_budget"]["settlement"]["settled_spent_ns"], 184080000000)
        self.assertEqual(
            step["screen_budget"]["remaining_ns"] - step["rewrite_validation"]["available_ns"],
            estimate,
        )
        for candidate in step["ranking"]:
            self.assertAlmostEqual(
                candidate["expected_total_card_seconds"] - candidate["expected_card_seconds"],
                184.08,
                places=7,
            )
            self.assertGreaterEqual(candidate["expected_card_seconds"], estimate / NS)
            self.assertEqual(candidate["screen_cost_forecast"]["reserve_ns"], estimate)

    def test_reject_unfunded_policy(self):
        f = self.f
        case = deepcopy(f.case)
        del case[fx.prefix.PIN]
        policy = dict(f.policy, case_sha256=digest(case), screen_cost_quantile_bp=8000)
        with self.assertRaisesRegex(ValueError, "settled screen"):
            paid.rank.plan(
                case, f.space, f.profile, policy, [], root=f.root, rewrite_reserves=self.unit.book
            )
