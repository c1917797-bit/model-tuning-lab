"""Synthetic CPU clocks exercise the estimator, not a speed claim."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import issue59 as q
from test_sensitivity43 import timeline

HERE = Path(__file__).resolve().parent
LIB = q.helper(HERE)


def point(serial=False, cost=1., comm=.5):
    x = timeline(serial, cost, comm)
    x["waits"] = [[r[-1], r[-1]] for r in x["comm"]]
    return x


def values(speed=.4, penalty=0.):
    out = {}
    for key in "CDEF":
        raw = point(key in "DF", 1.-speed if key in "DF" else 1.)
        duration = (raw["done"]+.1+penalty)*6
        out[key] = dict(burst_ms=duration, wall_ms=duration+.6, peak=1024,
                        timeline=[raw]*6 if key in "EF" else [])
    return out


def worker(geom, speed=.4):
    step, layer, n = geom
    k = (n+576)//1152*384
    v = values(speed)
    return dict(rows=n, step=step, layer=layer, phase="paired", complete=True,
                layout={"pieces":[k, k, n-2*k]}, samples=[
                    dict(order=LIB.ORDERS[(i-2) % 4], values=v) for i in range(14)])


class TestIssue59(unittest.TestCase):
    def test_exact_replay_and_new_dag(self):
        for comm in (.3, .7, 3.):
            e, f = point(False, 1., comm), point(True, .8, comm)
            old = LIB.nodes(e)
            same = q.replay(old, q.OLD)
            new = q.replay(old, q.NEW)
            for key, (a, b, _) in old.items():
                self.assertAlmostEqual(same[key][0], a)
                self.assertAlmostEqual(same[key][1], b)
            for key, parents in q.NEW.items():
                self.assertGreaterEqual(new[key][0], max((new[p][1] for p in parents), default=0.)-1e-8)
            self.assertLess(new["act", 1][0], new["down", 0][0])
            self.assertIn(("ar", 1), q.NEW["gate", 1])
            self.assertIn(("down", 0), q.NEW["ar", 3])
            self.assertIn(("ar", 3), q.NEW["q", 0])
            self.assertAlmostEqual(new["ar", 3][0], max(new["down", 0][1], new["ar", 2][1]))
            result = q.evaluate(LIB, e, f)
            self.assertLessEqual(result["optimistic"]-result["conservative"], .2+1e-8)

    def test_gains_not_added_and_overlap_moves(self):
        x = q.evaluate(LIB, point(), point(True, .6))
        self.assertAlmostEqual(x["conservative"], 0.)
        self.assertAlmostEqual(x["optimistic"], .4)
        self.assertGreater(x["old_gate1_hccl_ms"], 0.)
        self.assertAlmostEqual(x["optimistic_gate1_hccl_ms"], 0.)
        self.assertGreater(x["optimistic_down1_hccl_ms"], 0.)
        y = q.evaluate(LIB, point(), point(True, 1.1))
        self.assertEqual(y["gate1_borrowed_ms"], 0.)
        # A long SUM forces additional waits. Don't grant a local .4ms as a net saving.
        z = q.evaluate(LIB, point(False, 1., 4.), point(True, .6, 4.))
        self.assertLess(z["optimistic"], .4-1e-8)

    def test_rank_reselected(self):
        a, b = values(.4, .1), values(0.)
        result, rows = q.paired(LIB, [a, a, a, b])
        self.assertEqual(len(rows), 24)
        for clk in ("device", "wall_proxy"):
            self.assertAlmostEqual(result["optimistic"][clk], .1)

    def test_bad_evidence(self):
        e = point()
        with self.assertRaisesRegex(ValueError, "not serialized"):
            q.evaluate(LIB, e, e)
        bad = deepcopy(e)
        bad["waits"][0] = [0., 0.]
        with self.assertRaisesRegex(ValueError, "consumer"):
            q.evaluate(LIB, bad, point(True))
        bad = deepcopy(e)
        bad["comm"][3][0] = 0.
        with self.assertRaises(ValueError):
            q.evaluate(LIB, bad, point(True))
        with self.assertRaises(ValueError):
            q.paired(LIB, [values()]*3)
        rows = [worker(q.FRAMES[1]) for _ in range(4)]
        rows[1]["samples"][12]["order"] = "FDCE"
        with self.assertRaisesRegex(ValueError, "arm order"):
            q.frame(LIB, rows, q.FRAMES[1])

    def test_orders_threshold_and_memory(self):
        data = [.4]*12
        orders = list(LIB.ORDERS)*3
        self.assertTrue(q.summarize(data, orders)["clears_proxy"])
        self.assertFalse(q.summarize([.2609]*12, orders)["clears_proxy"])
        self.assertFalse(q.summarize([-.1, .9, .9, -.1]*3, orders)["clears_proxy"])
        for geom in q.FRAMES:
            row = q.frame(LIB, [worker(geom)]*4, geom)
            self.assertEqual(row["timed_rank_calls"], 288)
            self.assertFalse(row["conservative"]["clears_time_proxy"])
            self.assertTrue(row["optimistic"]["clears_time_proxy"])
            mem = row["memory"]
            self.assertGreater(mem["payload_peak_delta_bytes"], 0)
            self.assertEqual(mem["extra_act0_at_gate1_bytes"], row["pieces"][0]*4352*2)
            self.assertIsNone(mem["allocator_peak_change_bytes"])
            self.assertFalse(mem["allocator_gate_proven"])

    def test_sealed_input_and_rank_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"sensitivity43.py").write_bytes((HERE/"sensitivity43.py").read_bytes())
            owner = root/q.OWNER
            out = owner/"results"
            out.mkdir(parents=True)
            (owner/"exit_code").write_text("0")
            def write(path, doc):
                data = json.dumps(doc).encode()
                path.write_bytes(data)
                return sha256(data).hexdigest()
            cfg = dict(stage="contention43", pin=q.PLAN, ar_pieces=6,
                       same_weights=True, instrumented={"E":"C", "F":"D"})
            frames = [{}]*4 + [worker(geom) for geom in q.FRAMES]
            pins = [write(out/f"rank-{i}.json", dict(rank=i, physical=i+2, config=cfg, frames=frames))
                    for i in range(4)]
            audit = root/"audit.json"
            pin = write(audit, dict(config=cfg, ranks_sha256=pins, exact_chain_checks=4544,
                                    stored_output_substitution=False))
            with self.assertRaisesRegex(ValueError, "digest"):
                q.run(owner, audit)
            with patch.object(q, "AUDIT", pin):
                result = q.run(owner, audit)
                self.assertTrue(result["all_frames_time_proxy"]["optimistic"])
                self.assertFalse(result["eligible_for_holdout"] or result["formal"] or result["model_claim"])
                (out/"rank-2.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    q.run(owner, audit)


if __name__ == "__main__":
    unittest.main()
