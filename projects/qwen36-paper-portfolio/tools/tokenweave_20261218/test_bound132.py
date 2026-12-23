"""Synthetic CPU fixtures for S132. No measurements or production inputs."""
from copy import deepcopy
import json
import unittest

import bound132 as b
from test_cycle71_read import events
import test_read126 as fixture
import test_sensitivity43 as chain


def group(e):
    return [(e, e["done"])]*4


def tail(delay=.04):
    e = events()
    for i in range(2, 6):
        w = e[f"{i}/wait.5.start"]
        e[f"{i}/ar2.2.start"] = w
        e[f"{i}/ar2.2.end"] = w+delay
    return e


class ProducerBound(unittest.TestCase):
    def test_only_sum_is_deleted_and_ragged_tail_is_retained(self):
        record = chain.case(comm=.5)
        for row in record["E"]["timeline"]:
            x = row["q"][2][0]
            row["comm"][-1] = [x-.3, x-.2, x]
        # All six calls share the synthetic timeline. Add a real exposed tail
        # by delaying the last consumer only and preserving burst closure.
        row = record["E"]["timeline"][0]
        x = row["q"][2][0]
        row["comm"][-1] = [x, x+.1, x+.3]
        row["q"][2] = [x+.3, x+1.3]
        row["done"] += .3
        record["E"]["burst_ms"] += .3*6
        self.assertAlmostEqual(b.burst([record]*4, b.FRONT), 0.)
        self.assertAlmostEqual(b.burst([record]*4, b.ALL), .1)
        self.assertAlmostEqual(b.burst([record]*4, b.ALL, norm=True), .3)
        row["comm"][-1][1] = x+.31
        with self.assertRaises(ValueError):
            b.burst([record]*4, b.ALL)

    def test_contention_and_burst_reselection(self):
        slower = chain.case(cost=.7, bonus=.1)
        unchanged = chain.case(cost=1.)
        self.assertAlmostEqual(b.burst([slower]*4, b.FRONT), 0.)
        gain = b.burst([slower]*4, b.FRONT, relieve=True)
        self.assertGreater(gain, .1)
        self.assertAlmostEqual(b.burst([slower]*3+[unchanged], b.FRONT, relieve=True), .1)
        with self.assertRaisesRegex(ValueError, "rank count"):
            b.burst([slower]*3, b.ALL)

    def test_full_path_reference_and_stripe_ownership(self):
        frames = b.prepare([group(tail())])
        self.assertAlmostEqual(b.estimate(frames, b.FRONT), 0.)
        self.assertAlmostEqual(b.estimate(frames, b.ALL), .16)
        for f in (.1, .2, .5, .99):
            expected = b.c.restore_path(tail(), lambda _, ms, ref: f*ms, 1.)
            self.assertAlmostEqual(b.estimate(frames, b.ALL, range(9), f), expected)
        with self.assertRaisesRegex(ValueError, "scope"):
            b.estimate(frames, b.ALL, [10], .1)
        self.assertEqual(b.inverse(lambda f: 1.+f, .5), 0.)
        self.assertIsNone(b.inverse(lambda f: 1.+f, 3.))

    def test_only_slowest_complete_window_counts(self):
        busy = tail()
        busy["done"] += .055
        rows = [(busy, busy["done"])] + group(events())[:3]
        self.assertAlmostEqual(b.estimate(b.prepare([rows]), b.ALL), .055)
        with self.assertRaisesRegex(ValueError, "rank set"):
            b.prepare([rows[:3]])
        bad = events()
        bad["3/mlp.1.end"] = float("nan")
        with self.assertRaisesRegex(ValueError, "event"):
            b.prepare([group(bad)])

    def test_projection_inverse_is_conditional_on_route(self):
        t = 10.
        report = b.screen([group(events())], {"mixed_only": t})
        scopes = report["scopes"]
        self.assertIsNone(scopes["front_MLP"]["mixed_only"]["min_duration_cut_pct"])
        for name, fraction in (("all_MLP", 10/12), ("all_O_MLP_Q", 10/36)):
            value = scopes[name]["mixed_only"]
            self.assertTrue(value["can_reach_with_finite_speed"])
            self.assertAlmostEqual(value["min_duration_cut_pct"], 100*fraction, places=6)
            self.assertAlmostEqual(value["min_effective_speed_factor"], 1/(1-fraction), places=6)
        self.assertAlmostEqual(scopes["all_O_MLP_Q"]["saved_if_20pct_shorter_ms"], 7.2)
        self.assertAlmostEqual(scopes["front_O_MLP_Q"]["saved_if_20pct_shorter_ms"], 4.8)

    def test_separate_targets_and_tampered_receipts(self):
        wall = {"Q32": {"remaining_s": 10.2, "required_ms_per_selected_per_15_cycles": 10.,
                        "B": {"counts": {"mixed_large_even": 68}}}}
        tail_doc = dict(s65_sha256=b.WALL, Q32=dict(remaining_s=10.2, mixed_cycles=1020,
            B=dict(windows=dict(unbounded=dict(conditional_saved_s=2.04, required_mixed_ms_per_cycle=8.)))))
        self.assertEqual(b.targets(wall, tail_doc, "Q32"), dict(mixed_only=10., with_hypothetical_tail_recovery=8.))
        for key in ("remaining_s", "mixed_cycles"):
            altered = deepcopy(tail_doc)
            altered["Q32"][key] += 1
            with self.assertRaisesRegex(ValueError, "S65 source"):
                b.targets(wall, altered, "Q32")
        tail_doc["Q32"]["B"]["windows"]["unbounded"]["conditional_saved_s"] = 0.
        with self.assertRaisesRegex(ValueError, "S98 budget"):
            b.targets(wall, tail_doc, "Q32")

    def test_read_hhk_only_no_raw_data(self):
        f = fixture.Evidence()
        f.setUp()
        self.addCleanup(f.doCleanups)
        samples = b.q32(f.stage, f.pin)
        self.assertEqual(len(samples), 16)
        doc = b.screen(samples, {"mixed_only": 10.})
        self.assertAlmostEqual(doc["mean_slowest_ms"], events()["done"]*1.1)
        raw = json.dumps(doc, allow_nan=False)
        for name in ("2/begin", "pid", str(f.stage), "sha256", "tw126-test", "layout"):
            self.assertNotIn(name, raw)
        with self.assertRaisesRegex(ValueError, "digest"):
            b.q32(f.stage, "0"*64)


if __name__ == "__main__":
    unittest.main()
