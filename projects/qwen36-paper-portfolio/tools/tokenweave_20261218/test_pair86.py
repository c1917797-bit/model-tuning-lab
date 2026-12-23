"""Synthetic CPU controls for the S86 clock model, never device evidence."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pair86 as p
from test_split76 import point, values, worker


def long_gate():
    # O1 and O2 SUMs occupy [3,4] and [5,6]. Gate0 spans [3,6].
    # Once parallelized, both transfers occupy the same interval [3,4].
    row = point(comm=2.)
    row["main"][0][1] += 2.
    row["ops"][0] += 2.
    for segment in row["main"][1:] + row["comm"][3:] + row["q"] + row["waits"][1:]:
        segment[:] = [x+2. for x in segment]
    row["done"] += 2.
    return row


class Pair86(unittest.TestCase):
    def test_clipped_and_disjoint_union(self):
        self.assertEqual(p.union((2, 8), [(5, 6), (0, 3), (6, 9), (3, 4), (5, 6)]), 5.)
        self.assertEqual(p.union((2, 3), [(0, 1), (3, 4)]), 0.)
        self.assertEqual(p.union((2, 3), [(0, 4)]*6), 1.)
        with self.assertRaises(ValueError):
            p.union((0, 1), [(3, float("nan"))])

    def test_second_group_only_for_o2_and_norm_fence(self):
        e = point(comm=4.)
        total, starts, ends = p.replay(e)
        self.assertLess(total, e["done"])
        self.assertEqual(starts["sum", 2], max(ends["norm", 0], ends["o", 2]))
        self.assertEqual(starts["sum", 2], starts["sum", 1])
        self.assertEqual(starts["norm", 2], ends["norm", 1])
        for i in range(6):
            producer = ("o", i) if i < 3 else ("main", 3*(i-3)+2)
            consumer = ("main", 3*i) if i < 3 else ("q", i-3)
            self.assertGreaterEqual(starts["sum", i], ends[producer])
            self.assertGreaterEqual(starts["norm", i], ends["sum", i])
            self.assertGreaterEqual(starts[consumer], ends["norm", i])
            if i:
                self.assertGreaterEqual(starts["norm", i], ends["norm", i-1])
                if i != 2:
                    self.assertGreaterEqual(starts["sum", i], ends["norm", i-1])
        self.assertAlmostEqual(total-ends["q", 2], .1)

    def test_dispatch_gap_carries_to_join(self):
        e = point(comm=.4)
        e["comm"][2][0] += .1
        _, starts, ends = p.replay(e)
        self.assertEqual(starts["sum", 2], ends["o", 2])
        self.assertAlmostEqual(starts["norm", 2] - ends["sum", 2], .1)
        self.assertAlmostEqual(starts["norm", 2], e["comm"][2][1])
        with self.assertRaises(ValueError):
            p.replay(e, gain=1.)

    def test_recover_excess_once_and_propagate(self):
        e, f = long_gate(), point(True, 2., 2.)
        lib = p.c.helper(Path(__file__).resolve().parent)
        p.s.validate(lib, e, False)
        p.s.validate(lib, f, True)
        savings, obs = p.evaluate(e, f)
        self.assertEqual(obs["gate0_union_before_ms"], 2.)
        self.assertEqual(obs["gate0_union_after_ms"], 1.)
        self.assertEqual(obs["simultaneous_o1_o2_ms"], 1.)
        self.assertEqual(obs["gate0_excess_ms"], 1.)
        self.assertEqual(obs["gate0_proportional_ms"], .5)
        self.assertEqual(obs["gate0_upper_ms"], 1.)
        self.assertEqual(savings["fixed"], 0.)
        self.assertAlmostEqual(savings["proportional"], .5)
        self.assertAlmostEqual(savings["upper"], 1.)
        _, obs = p.evaluate(e, point(True, 3., 2.))
        self.assertEqual(obs["gate0_upper_ms"], 0.)

    def test_no_credit_for_shared_time_or_shifted_wait(self):
        for duration in (.4, 1.5, 2.):
            savings, obs = p.evaluate(point(comm=duration), point(True, .8, duration))
            self.assertGreaterEqual(obs["gate0_union_after_ms"], obs["gate0_union_before_ms"])
            self.assertEqual(savings, dict.fromkeys(p.MODES, 0.))
        e = point(comm=4.)
        # Gate1 is behind Norm1. Removing Gate0 work can yield no extra net gain.
        self.assertAlmostEqual(p.replay(e)[0], p.replay(e, gain=.5)[0])

    def test_slowest_rank_reselection_and_count(self):
        r0, r1 = values(), values(.3)
        for key in p.s.CLOCKS.values():
            r1["E"][key] = r0["E"][key]-.6
        scores, obs = p.paired([r0, r1, r0, r0])
        self.assertEqual(len(obs), 24)
        for mode in p.MODES:
            for clock in p.s.CLOCKS:
                stat = scores[mode][clock]
                self.assertEqual((stat["slow_before"], stat["slow_after"]), (0, 1))
                self.assertAlmostEqual(stat["saving_ms"], .1)
        with self.assertRaisesRegex(ValueError, "four ranks"):
            p.paired([r0]*3)
        r0["E"]["timeline"].pop()
        with self.assertRaisesRegex(ValueError, "six calls"):
            p.paired([r0]*4)

    def test_real_reader_chain_with_temporary_signed_fixture(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"sensitivity43.py").write_bytes(Path(__file__).with_name("sensitivity43.py").read_bytes())
            owner = root/p.c.OWNER
            out = owner/"results"
            out.mkdir(parents=True)
            (owner/"exit_code").write_text("0")
            def write(path, doc):
                body = json.dumps(doc).encode()
                path.write_bytes(body)
                return sha256(body).hexdigest()
            cfg = dict(stage="contention43", pin=p.c.PLAN, ar_pieces=6,
                       same_weights=True, instrumented={"E": "C", "F": "D"})
            frames = [{}]*4 + [worker(g) for g in p.c.FRAMES]
            pins = [write(out/f"rank-{i}.json", dict(rank=i, physical=i+2, config=cfg, frames=frames))
                    for i in range(4)]
            audit = root/"audit.json"
            pin = write(audit, dict(config=cfg, ranks_sha256=pins, exact_chain_checks=4544,
                                    stored_output_substitution=False))
            with self.assertRaisesRegex(ValueError, "digest"):
                p.run(owner, audit)
            with patch.object(p.c, "AUDIT", pin):
                result = p.run(owner, audit)
                self.assertEqual([x["timed_rank_calls"] for x in result["frames"]], [288]*4)
                self.assertEqual(result["summary"]["fixed"]["frames_clearing_time_proxy"], 4)
                self.assertFalse(any(result[key] for key in ("formal", "model_claim", "peak_gate_proven",
                                                              "numerical_gate_passed", "q64_measured")))
                json.dumps(result, sort_keys=True, allow_nan=False)
                (out/"rank-3.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "digest"):
                    p.run(owner, audit)


if __name__ == "__main__":
    unittest.main()
