"""S134. CPU fixtures test sensitivity logic only."""
import unittest

import contention134 as c
from test_sensitivity43 import worker, case, timeline
from test_cycle71_read import events


def workers(cost=1.):
    records = [worker(7200) for _ in range(4)]
    for rank in records:
        for sample in rank["samples"]:
            sample["values"] = case(cost=cost)
    return records


class TestContention(unittest.TestCase):
    def test_isolate_measured_penalty(self):
        rates, report = c.fit(workers())
        self.assertAlmostEqual(report["measured_serial_penalty_ms"]["device"], 3)
        self.assertAlmostEqual(report["measured_serial_penalty_ms"]["wall"], 3)
        for value in report["counterfactual_saved_ms"].values():
            self.assertAlmostEqual(value, 0)
        self.assertTrue(all(v == 0 for row in rates for values in row.values() for v in values.values()))

    def test_gate_down_q_leave_activation(self):
        rates, report = c.fit(workers(.8))
        r = rates[0]
        self.assertAlmostEqual(r["gate"]["mlp", 0], .2/3)
        self.assertAlmostEqual(r["down"]["mlp", 1], .2/3)
        self.assertAlmostEqual(r["q"]["q", 2], .2)
        self.assertAlmostEqual(r["q"]["mlp", 0], 0.)
        self.assertAlmostEqual(r["faster_only"]["mlp", 2], .4/3)
        self.assertGreater(report["counterfactual_saved_ms"]["signed"], 0)
        self.assertLess(report["counterfactual_saved_ms"]["exposed_only"],
                        report["counterfactual_saved_ms"]["faster_only"])

    def test_retain_serial_regressions_and_check_dependencies(self):
        rates, report = c.fit(workers(1.2))
        self.assertLess(rates[2]["signed"]["q", 1], 0.)
        self.assertLess(report["counterfactual_saved_ms"]["signed"], 0.)
        self.assertAlmostEqual(report["counterfactual_saved_ms"]["faster_only"], 0.)
        with self.assertRaisesRegex(ValueError, "overlap"):
            c.deltas(timeline(), timeline())
        with self.assertRaisesRegex(ValueError, "order"):
            rows = workers()
            rows[1]["samples"][3]["order"] = "FECD"
            c.fit(rows)

    def test_free_joins_and_reference(self):
        e = events()
        for i in range(2, 6):
            w = e[f"{i}/wait.5.start"]
            e[f"{i}/ar2.2.start"] = w
            e[f"{i}/ar2.2.end"] = w+.04
        cuts = {(k, i): .2 for k in ("mlp", "q") for i in range(3)}
        for free in (False, True):
            val = c.window(e, [cuts]*4, "faster_only", free)
            expected = c.b.c.restore_path(e, lambda k, ms, _: 0 if k.startswith("o") else .2*ms,
                                          float(free))
            self.assertAlmostEqual(val, expected)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            c.window(e, [cuts]*3, "faster_only")
        with self.assertRaisesRegex(ValueError, "range"):
            c.window(e, [{("q", 2): 1.01}]*4, "faster_only")

    def test_full_rank_reselection_and_width_mapping(self):
        e, s = events(), events()
        s["done"] += .07
        rows = [[(s, s["done"])]+[(e, e["done"])]*3]
        rates = c.fit(workers(.8))[0]
        zero = c.fit(workers())[0]
        by_height = {k: rates for k in (7184, 7200, 7722, 7218)}
        def evaluate():
            return c.screen(rows, {"mixed_only": 10.}, by_height)["projected_saved_ms"]["q"]
        both = evaluate()["mean_ms"]
        self.assertGreater(both, .1)
        by_height[7184] = by_height[7722] = zero
        dense_only = evaluate()
        self.assertAlmostEqual(dense_only["mean_ms"], both/4)
        self.assertAlmostEqual(dense_only["residual_at_best_ms"]["mixed_only"], 10.-both/4)
        by_height[7200] = by_height[7218] = rates[:1]+zero[1:]
        self.assertAlmostEqual(evaluate()["mean_ms"], .07)
        with self.assertRaisesRegex(ValueError, "rank set"):
            c.screen([rows[0][:3]], {"mixed_only": 10.}, by_height)


if __name__ == "__main__":
    unittest.main()
