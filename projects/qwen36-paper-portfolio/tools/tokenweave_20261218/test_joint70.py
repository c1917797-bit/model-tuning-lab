"""CPU-only synthetic tests for S70. Real samples stay on the evidence host."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import joint70 as j
from test_critical33 import mock_events
from tw_inputs import shapes


def sample(n=7200, delay=0.):
    clocks = []
    for r in range(4):
        raw = mock_events(delay)
        metrics = dict(whole=65.-r+4*delay, attention=10., gdn=8., fia=8., fla=6.,
                       o=12., mlp=16., q=12., wait_sum=4*delay)
        clocks.append((raw, metrics))
    return dict(n=n, tasks=j.work(n), step=8, slow=0, ranks=clocks)


class Joint(unittest.TestCase):
    def test_logical_work_and_widths(self):
        for n in range(7168, 8065, 2):
            tasks = j.work(n)
            self.assertEqual(len(tasks), 36)
            k = j.width(n)
            for i in range(2, 6):
                dims = shapes(n, i)
                for op, tags in (("o", ["wo"]), ("mlp", ["wup", "wd"]), ("q", ["wq"])):
                    for idx, rows in enumerate([k, k, n-2*k]):
                        got = dict(tasks[9*(i-2):9*(i-1)])[f"{op}.{idx}"]
                        expected = sum(2*rows*dims[t][0]*dims[t][1] for t in tags)/1e9
                        self.assertAlmostEqual(got, expected)
        for n in (7167, 7201, 8066, 7200.):
            with self.assertRaises(ValueError):
                j.work(n)

    def test_communication_exposed(self):
        entry = sample()
        e = entry["ranks"][0][0]
        self.assertAlmostEqual(j.path(e, entry["tasks"], 0., 0.), 0.)
        self.assertAlmostEqual(j.path(e, entry["tasks"], None, 0.), 40.)
        # All nine calls per edge last exactly 80 GFLOP/100 TF/s
        # except MLP0, whose original duration is twice as long.
        tasks = [(key, 80.) for key, _ in entry["tasks"]]
        self.assertAlmostEqual(j.path(e, tasks, 100., 0.), 11.2)
        self.assertAlmostEqual(j.path(e, tasks, 10., 0.), 0.)
        busy = mock_events(5.)
        self.assertLess(j.path(busy, tasks, 100., 0.), 11.2)
        self.assertGreater(j.path(busy, tasks, 100., .2), j.path(busy, tasks, 100., 0.))
        with self.assertRaises(ValueError):
            j.path(e, tasks[::-1], 100., 0.)
        with self.assertRaises(ValueError):
            j.path(e, tasks, float("nan"), 0.)

    def test_nested_core_and_critical_rank(self):
        s = sample()
        z = j.project([s], 0., 0.)
        out = j.scenario(z, 9.)
        self.assertAlmostEqual(out["required_core_pct"]["both"], 50.)
        self.assertAlmostEqual(out["required_core_pct"]["attention"], 90.)
        self.assertIsNone(out["required_core_pct"]["gdn"])
        self.assertAlmostEqual(out["required_core_pct"]["fia_fla"], 900/14)
        # Rank 1 becomes critical once rank 0's longer core shortens.
        s["ranks"][1][1].update(attention=2., gdn=2., fia=1., fla=1.)
        z = j.project([s], 0., 0.)
        self.assertAlmostEqual(j.estimate(z, "both", .5), 3.)
        self.assertIsNone(j.scenario(z, 6.)["required_core_pct"]["both"])
        s["ranks"][1][1]["fla"] = 3.
        with self.assertRaisesRegex(ValueError, "nested core"):
            j.project([s], 0., 0.)
        s["ranks"].pop()
        with self.assertRaisesRegex(ValueError, "four clocks"):
            j.project([s], 0., 0.)

    def test_thresholds(self):
        report = j.frontier([sample()], 0., {"low": 10., "high": 41.})
        self.assertTrue(report["low"]["projection_and_comm_can_cover"])
        self.assertFalse(report["high"]["projection_and_comm_can_cover"])
        self.assertIsNone(report["high"]["min_rate_up_to_1000_tflops"])
        rate = report["low"]["min_rate_up_to_1000_tflops"]
        self.assertGreater(rate, 0)
        self.assertAlmostEqual(j.estimate(j.project([sample()], rate, 0.)), 10., places=5)
        self.assertAlmostEqual(report["high"]["cases"]["zero_duration"]["need_more_ms"], 1.)
        self.assertEqual(report["low"]["cases"]["zero_duration"]["required_core_pct"]["both"], 0.)
        json.dumps(report, allow_nan=False)

    def test_targets_and_ledger(self):
        doc = json.loads((Path(__file__).resolve().parents[4] / ".agents" / "experiments" /
            "exp-20261222-tokenweave-bridge-and-cache.yaml").read_bytes())["S65"]
        self.assertEqual(doc["files"]["report.json"], j.WALL)
        prior = dict(owner="example", audit="example", cycles_per_step=15,
                     historical_steps=269, required_ms=12.237)
        with patch.object(j, "inputs", return_value=([sample()], prior)):
            out = j.screen(None, "Q64", doc["Q64"])
            by = out["by_comm_reduction_pct"]["0"]
            self.assertAlmostEqual(by["current"]["target_ms"], 10.135694984690526)
            self.assertEqual(by["historical_C"]["target_ms"], 12.237)
            self.assertEqual(out["selected_steps"], 273)
            self.assertEqual(out["historical_steps"], 269)
            doc["Q64"]["remaining_s"] = 16.765
            with self.assertRaisesRegex(ValueError, "S65 goal"):
                j.screen(None, "Q64", doc["Q64"])
        with patch.object(j.wall65, "read", return_value=doc), patch.object(j, "read", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "wall report"):
                j.run(Path("."))


if __name__ == "__main__":
    unittest.main()
