"""Prevent step feedback from relaxing prior gates or learning from held-out clocks."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_step_feedback as feedback
    import switch_step_forecast as model


def pair(batch=1, limit=8):
    metrics = {
        k: dict(median_drop=0.0, aa_mad=0.01, veto=False, supported=False)
        for k in (*feedback.noise.STEPS, "worst", "decode")
    }

    def choice(cuts):
        return dict(
            cuts=cuts + [1] * 8,
            passed=True,
            total_margin=0.1,
            native_prefill_share=0.5,
            metrics=deepcopy(metrics),
        )

    return [
        dict(
            batch=batch,
            limit=limit,
            input=f"{f}-{batch}",
            family=f,
            native=[limit] + [1] * (24 - limit),
            options=dict(patched=choice([8, 8]), tail=choice([8, 7, 1])),
        )
        for f in ("distinct", "shared")
    ]


def slow(row, step, *, support=True):
    row["options"]["tail"]["metrics"][step].update(median_drop=-0.08, veto=True, supported=support)


def confirmed():
    return dict(batch=1, limit=8, review=True, selected="tail", cuts=[8, 7, 1] + [1] * 8)


class Feedback(unittest.TestCase):
    def test_new_interior_hold_cannot_silently_replace_the_schedule(self):
        old = pair()
        new = pair()
        slow(new[0], "step3", support=False)
        d = feedback.route(old, new, confirmed())
        self.assertTrue(d["additional_hold"])
        self.assertEqual(d["selected"], "native")
        self.assertEqual(d["cuts"], old[0]["native"])
        self.assertFalse(d["review"])
        self.assertEqual(d["options"]["tail"]["action"], "check_clock_stability")
        self.assertEqual(d["options"]["tail"]["families"]["distinct"]["transient"], ["step3"])

    def test_different_positions_or_families_do_not_confirm_a_common_bottleneck(self):
        old, new = pair(), pair()
        slow(old[0], "step3")
        slow(new[0], "step4")
        slow(old[1], "step3")
        slow(new[1], "step3")
        item = feedback.route(old, list(reversed(new)), confirmed())["options"]["tail"]
        self.assertEqual(item["common"], [])
        self.assertEqual(item["action"], "inspect_family_effect")
        slow(new[0], "step3")
        item = feedback.route(old, new, confirmed())["options"]["tail"]
        self.assertEqual(item["common"], ["step3"])
        self.assertEqual(item["action"], "inspect_common_steps")

    def test_preserve_upstream_native_and_reject_mixed_schedules(self):
        a, b = pair(), pair()
        retained = dict(confirmed(), selected="native", review=False, cuts=a[0]["native"])
        self.assertFalse(feedback.route(a, b, retained)["review"])
        self.assertTrue(feedback.route(a, b, confirmed())["review"])
        b[0]["options"]["tail"]["passed"] = False
        with self.assertRaises(ValueError):
            feedback.route(a, b, confirmed())
        b[0]["options"]["tail"]["cuts"][0] = 9
        with self.assertRaises(ValueError):
            feedback.route(a, b, retained)

    def test_reject_incomplete_or_different_cell(self):
        a, b = pair(), pair()
        for other in (pair(5), b[:1], [b[1], b[1]]):
            with self.assertRaises(ValueError):
                feedback.route(a, other, confirmed())
        b[1]["options"]["tail"]["metrics"].pop("step2")
        with self.assertRaises(ValueError):
            feedback.route(a, b, confirmed())


class TemporalForecast(unittest.TestCase):
    def setUp(self):
        self.history = {(b, 8): pair(b) for b in (1, 5, 8)}
        self.prices = [dict(batch=b, limit=8, active_ns=n) for b, n in ((1, 10), (5, 11), (8, 15))]

    def test_price_both_directions_including_exact_boundary(self):
        plan = model.forecast(self.history, self.prices, 21)
        self.assertEqual(plan["training_rows"], 6)
        self.assertEqual(
            {r["batch"]: r["successors"] for r in plan["ranking"]},
            {1: [[5, 8]], 5: [[1, 8]], 8: []},
        )
        limited = model.forecast(self.history, self.prices, 10)
        self.assertEqual(len(limited["ranking"]), 1)
        point = limited["ranking"][0]
        self.assertEqual(point["one"], point["two"])
        self.assertEqual(len(limited["skipped"]), 2)
        with patch.object(model.planner, "search", side_effect=AssertionError):
            empty = model.forecast(self.history, self.prices, 0)
        self.assertIsNone(model.evaluate(empty, self.history)["one_brier"])

    def test_forecast_does_not_change_with_holdout_or_input_order(self):
        expected = model.forecast(self.history, self.prices, 21)
        old = deepcopy(expected)
        observed = deepcopy(self.history)
        first = expected["ranking"][0]
        k = model.key(first)
        self.assertEqual(model.evaluate(expected, observed)["reuse_brier"], 0)
        observed[k][0]["options"][first["name"]]["metrics"]["step6"]["median_drop"] = -0.15
        result = model.evaluate(expected, observed)
        self.assertEqual(result["reuse_brier"], 1 / 3)
        self.assertIsNone(result["two_step_outcome"])
        self.assertEqual(expected, old)
        self.assertEqual(
            model.forecast(dict(reversed(list(self.history.items()))), self.prices[::-1], 21), old
        )
        observed[k][0]["options"][first["name"]]["cuts"][0] = 6
        with self.assertRaises(ValueError):
            model.evaluate(expected, observed)

    def test_failed_options_cannot_displace_eligible_ones(self):
        for p in self.history.values():
            p[1]["options"]["patched"]["passed"] = False
            p[1]["options"]["tail"]["total_margin"] = 0.01
        self.assertEqual(
            {r["name"] for r in model.forecast(self.history, self.prices, 21)["ranking"]}, {"tail"}
        )

    def test_duplicate_cost_false_budget_or_missing_family(self):
        with self.assertRaises(ValueError):
            model.forecast(self.history, self.prices * 2, 100)
        with self.assertRaises(ValueError):
            model.forecast(self.history, self.prices, True)
        self.history[1, 8].pop()
        with self.assertRaises(ValueError):
            model.forecast(self.history, self.prices, 100)


if __name__ == "__main__":
    unittest.main()
