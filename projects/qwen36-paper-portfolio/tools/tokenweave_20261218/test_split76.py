"""CPU-only synthetic tests for S76. No trace from the evidence host."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import split76 as s
from test_sensitivity43 import timeline


HERE = Path(__file__).resolve().parent
LIB = s.c.helper(HERE)


def point(serial=False, cost=1., comm=4.):
    row = timeline(serial, cost, comm)
    row["ops"] = [b-a for a, b in row["main"]]
    parents = row["o"] + row["main"][2::3]
    previous = [row["o"][2], *row["main"][2::3], *row["q"][:2]]
    consumers = row["main"][::3]+row["q"]
    row["waits"] = [[after[0] if serial else before[1], after[0]]
                    for before, after in zip(previous, consumers)]
    row["extra"] = [[t[1], step[-1]] for t, step in zip(parents, row["comm"])] if serial else []
    return row


def values(comm=4., speed=.2):
    rows = {}
    for key in "CDEF":
        serial = key in "DF"
        row = point(serial, 1.-speed if serial else 1., comm)
        burst = (row["done"]+.1)*6
        rows[key] = dict(burst_ms=burst, wall_ms=burst+.6, timeline=[row]*6 if key in "EF" else [])
    return rows


def worker(geom):
    step, layer, n = geom
    k = (n+576)//1152*384
    v = values()
    return dict(rows=n, step=step, layer=layer, phase="paired", complete=True,
                layout={"pieces": [k, k, n-2*k]}, samples=[
                    dict(order=LIB.ORDERS[(i-2) % 4], values=v) for i in range(14)])


class Split(unittest.TestCase):
    def test_order_and_control(self):
        e = point()
        base, _, _ = s.replay(e, split=False)
        self.assertAlmostEqual(base, e["done"])
        done, starts, ends = s.replay(e)
        self.assertLess(done, base)
        self.assertLess(starts["sum", 1], ends["norm", 0])
        for i in range(6):
            prior = ("o", i) if i < 3 else ("main", (i-3)*3+2)
            next_key = ("main", i*3) if i < 3 else ("q", i-3)
            self.assertGreaterEqual(starts["sum", i], ends[prior])
            self.assertGreaterEqual(starts["norm", i], ends["sum", i])
            self.assertGreaterEqual(starts[next_key], ends["norm", i])
            for role in ("sum", "norm"):
                if i:
                    self.assertGreaterEqual(starts[role, i], ends[role, i-1])
        self.assertAlmostEqual(done-ends["q", 2], .1)

    def test_no_false_credit(self):
        e = point(comm=.4)
        f = point(True, .7, .4)
        result = s.evaluate(LIB, e, f)
        self.assertAlmostEqual(result["split"], 0.)
        self.assertGreater(result["fast_split"], .261)
        self.assertAlmostEqual(result["fast_split"], result["fast"])
        data, _ = s.paired(LIB, [values(.4)]*4)
        self.assertGreater(data["optimistic"]["device"]["saving_ms"], .261)
        self.assertAlmostEqual(data["optimistic_increment"]["device"]["saving_ms"], 0.)

    def test_measured_wait_and_stream_residuals(self):
        e = point()
        e["comm"][1][0] += .2
        e["waits"][0][0] += .25
        control = s.replay(e, split=False)
        self.assertAlmostEqual(control[0], e["done"])
        _, starts, ends = s.replay(e)
        self.assertAlmostEqual(starts["sum", 1]-ends["sum", 0], .2)
        self.assertAlmostEqual(starts["main", 0], ends["norm", 0])
        # A long prior norm can remain the limiting edge on the norm lane.
        busy = point()
        busy["comm"][0][1] = busy["comm"][0][0]+.25
        busy["comm"][1][1] = busy["comm"][1][0]+.25
        _, t, b = s.replay(busy)
        self.assertLess(b["sum", 1], b["norm", 0])
        self.assertEqual(t["norm", 1], b["norm", 0])

    def test_reselect_on_entire_burst(self):
        a, b = values(), values(.3)
        for clk in s.CLOCKS.values():
            b["E"][clk] = a["E"][clk]-.6
        paired, _ = s.paired(LIB, [a, b, a, a])
        for clk in s.CLOCKS:
            item = paired["fixed"][clk]
            self.assertEqual((item["slow_before"], item["slow_after"]), (0, 1))
            self.assertAlmostEqual(item["saving_ms"], .1)
        self.assertGreater(paired["fixed"]["rank_ms"][0], .1)
        self.assertAlmostEqual(paired["fixed"]["rank_ms"][1], 0.)

    def test_rejection(self):
        for label, corrupt in (
                ("missing", lambda e: e.pop("ops")),
                ("duration", lambda e: e["ops"].__setitem__(2, 0.)),
                ("norm", lambda e: e["comm"][1].__setitem__(1, e["comm"][1][2])),
                ("wait", lambda e: e["waits"][0].__setitem__(1, 0.)),
                ("serial", lambda e: e["extra"].append([0., 0.])),
                ("main", lambda e: e["main"][1].__setitem__(0, float("nan")))):
            x = point()
            corrupt(x)
            with self.subTest(label=label), self.assertRaises(ValueError):
                s.evaluate(LIB, x, point(True))
        with self.assertRaises(ValueError):
            s.evaluate(LIB, point(), point())
        with self.assertRaises(ValueError):
            s.paired(LIB, [values()]*3)
        ranks = [worker(s.c.FRAMES[1]) for _ in range(4)]
        ranks[1]["samples"][3]["order"] = "DCEF"
        with self.assertRaisesRegex(ValueError, "order"):
            s.frame(LIB, ranks, s.c.FRAMES[1])

    def test_owner_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"sensitivity43.py").write_bytes((HERE/"sensitivity43.py").read_bytes())
            owner = root/s.c.OWNER
            out = owner/"results"
            out.mkdir(parents=True)
            (owner/"exit_code").write_text("0")
            def write(path, doc):
                body = json.dumps(doc).encode()
                path.write_bytes(body)
                return sha256(body).hexdigest()
            cfg = dict(stage="contention43", pin=s.c.PLAN, ar_pieces=6,
                       same_weights=True, instrumented={"E": "C", "F": "D"})
            frames = [{}]*4 + [worker(geom) for geom in s.c.FRAMES]
            pins = [write(out/f"rank-{i}.json", dict(rank=i, physical=i+2, config=cfg, frames=frames))
                    for i in range(4)]
            audit = root/"audit.json"
            pin = write(audit, dict(config=cfg, ranks_sha256=pins, exact_chain_checks=4544,
                                    stored_output_substitution=False))
            with self.assertRaisesRegex(ValueError, "digest"):
                s.run(owner, audit)
            with patch.object(s.c, "AUDIT", pin):
                result = s.run(owner, audit)
                self.assertEqual(result["summary"]["fixed"]["frames_clearing_time_proxy"], 4)
                self.assertFalse(result["formal"] or result["model_claim"] or result["peak_gate_proven"])
                self.assertEqual(len(result["summary"]["fixed"]["ranks"]), 4)
                json.dumps(result, sort_keys=True, allow_nan=False)
                (out/"rank-3.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    s.run(owner, audit)


if __name__ == "__main__":
    unittest.main()
