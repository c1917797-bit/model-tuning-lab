"""Synthetic CPU controls. No model timing or device use."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import comm67 as c
from test_issue59 import point, values, worker


HERE = Path(__file__).parent.resolve()
LIB = c.helper(HERE)


class Exposure(unittest.TestCase):
    def test_six_by_six(self):
        # Gate0 coincides with O2. Gate1 and Gate2 coincide with Down0 and Down1.
        row = c.evaluate(LIB, point(), point(True, .6))
        self.assertEqual(len(row["cells"]), 6)
        for i in range(3):
            gate = row["cells"]["gate", i]
            for field in ("norm", "hccl"):
                self.assertEqual(gate[field], [.25 if j == i+2 else 0. for j in range(6)])
                self.assertEqual(row["cells"]["down", i][field], [0.]*6)
            self.assertEqual(gate["exposure"]["tail_hccl"], .25 if not i else 0.)
        scores = row["savings"]
        self.assertAlmostEqual(scores["norm_gate"], .75)
        self.assertAlmostEqual(scores["tail_gate"], .25)
        self.assertAlmostEqual(scores["norm_gate"], scores["norm_both"])
        m = c.matrix([row]*8)
        self.assertEqual(m["gate0"]["hccl_hits"], [0, 0, 8, 0, 0, 0])
        self.assertEqual(m["gate0"]["norm_mean_ms"], [0., 0., .25, 0., 0., 0.])
        self.assertEqual(m["gate1"]["total_exposure_median_ms"]["norm"], .25)

    def test_positive_EF_cap_and_slow_norm(self):
        for speed in (.4, .1, 0., -.2):
            z = c.evaluate(LIB, point(), point(True, 1.-speed))
            saved = z["savings"]
            self.assertAlmostEqual(saved["norm_gate_stall"], .75)
            self.assertAlmostEqual(saved["norm_gate"], 3*max(0., min(speed, .25)))
        z = c.evaluate(LIB, point(comm=2.), point(True, .6, comm=2.))
        saved = z["savings"]
        self.assertLess(saved["norm_cost125_only"], 0.)
        self.assertLess(saved["norm_both_slow125"], saved["norm_both"])
        self.assertTrue(any(sum(z["cells"]["down", i]["norm"]) > 0 for i in range(3)))

    def test_reselect_max_after_six_calls(self):
        ranks = [values(.4, .1), values(0.), values(.4), values(.4)]
        projected, calls = c.paired(LIB, ranks)
        self.assertEqual(len(calls), 24)
        for clk in ("device", "wall_proxy"):
            self.assertAlmostEqual(projected["norm_gate"][clk], .1)
            self.assertAlmostEqual(projected["norm_gate_stall"][clk], .75)
        # Re-ordering ranks should not alter the most expensive path.
        self.assertEqual(projected, c.paired(LIB, list(reversed(ranks)))[0])

    def test_reject_bad_dependency_or_coverage(self):
        for field in ("wait", "ar", "order", "serial"):
            a, b = point(), point(True, .6)
            if field == "wait":
                a["waits"][2] = [0., 0.]
            elif field == "ar":
                a["comm"][2][1] = a["comm"][2][0]
            elif field == "order":
                a["main"][3][0] = 0.
            else:
                b = point(False, .6)
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.evaluate(LIB, a, b)
        with self.assertRaises(ValueError):
            c.paired(LIB, [values()]*3)
        rows = [worker(c.FRAMES[1]) for _ in range(4)]
        rows[0]["samples"][12]["order"] = "DCEF"
        with self.assertRaisesRegex(ValueError, "arm order"):
            c.frame(LIB, rows, c.FRAMES[1])

    def test_no_differential_no_credit(self):
        data = [worker(c.FRAMES[0], speed=0.) for _ in range(4)]
        result = c.frame(LIB, data, c.FRAMES[0])
        self.assertEqual(result["timed_rank_calls"], 288)
        self.assertFalse(result["scenarios"]["norm_gate"]["clears_time_proxy"])
        self.assertTrue(result["scenarios"]["norm_gate_stall"]["clears_time_proxy"])
        orders = list(LIB.ORDERS)*3
        self.assertTrue(c.summarize([.261]*12, orders)["clears_proxy"])
        self.assertFalse(c.summarize([.2609]*12, orders)["clears_proxy"])
        self.assertFalse(c.summarize([-.1, .9, .9, -.1]*3, orders)["clears_proxy"])
        self.assertFalse(c.summarize([-.1, .9]*6, orders)["clears_proxy"])

    def test_sealed_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"sensitivity43.py").write_bytes((HERE/"sensitivity43.py").read_bytes())
            owner = root/c.OWNER
            out = owner/"results"
            out.mkdir(parents=True)
            (owner/"exit_code").write_text("0")
            def write(path, doc):
                body = json.dumps(doc).encode()
                path.write_bytes(body)
                return sha256(body).hexdigest()
            cfg = dict(stage="contention43", pin=c.PLAN, ar_pieces=6,
                       same_weights=True, instrumented={"E":"C", "F":"D"})
            frames = [{}]*4 + [worker(geom) for geom in c.FRAMES]
            pins = [write(out/f"rank-{i}.json", dict(rank=i, physical=i+2, config=cfg, frames=frames))
                    for i in range(4)]
            audit = root/"audit.json"
            pin = write(audit, dict(config=cfg, ranks_sha256=pins, exact_chain_checks=4544,
                                    stored_output_substitution=False))
            with self.assertRaisesRegex(ValueError, "digest"):
                c.run(owner, audit)
            with patch.object(c, "AUDIT", pin):
                result = c.run(owner, audit)
                self.assertTrue(result["all_frames_time_proxy"]["norm_gate"])
                self.assertEqual(result["frames_clearing_time_proxy"]["tail_gate"], 0)
                self.assertFalse(result["eligible_for_holdout"] or result["formal"] or result["model_claim"])
                json.dumps(result, sort_keys=True, allow_nan=False)
                (out/"rank-2.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    c.run(owner, audit)


if __name__ == "__main__":
    unittest.main()
