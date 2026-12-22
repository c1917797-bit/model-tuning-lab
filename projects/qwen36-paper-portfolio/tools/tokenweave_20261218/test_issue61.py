"""CPU contract tests only. No timing or memory claims."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import issue61 as s
import test_joint41 as fixture


class TestIssue61(unittest.TestCase):
    setUpClass = classmethod(fixture.Replay.setUpClass.__func__)
    setUp = fixture.Replay.setUp
    prep = fixture.Replay.prep

    def engine(self):
        lib = s.engine()
        lib.weights = lambda width: ("wo", "wup", "wq") if width == 5 else s.j.select37.weights(width)
        names = lib.choices("goz", s.MODE)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        return lib, lib.configure(self.prev, self.geom, table, names, None)

    def test_selective_layout_and_order(self):
        lib, cfg = self.engine()
        self.assertEqual(cfg["pin"], s.j.identity({k:v for k,v in cfg.items() if k != "pin"}))
        self.assertEqual(cfg["stage"], "issue61")
        self.assertTrue(cfg["same_weights"] and cfg["ba_logical"] and not cfg["ba_executed"])
        self.assertEqual(cfg["program_sha256"]["C"], cfg["parent_core_sha256"])
        self.assertNotEqual(*cfg["program_sha256"].values())
        for width, count in ((3584, 2), (4096, 3)):
            fmt = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), s.NAMES, width)
            self.assertEqual(fmt["actual"]["C"], fmt["actual"]["Z"])
            self.assertEqual(len(fmt["packed"]), count)
            self.assertEqual(fmt["actual"]["C"]["wd"], 2)
            self.assertEqual(fmt["actual"]["C"]["wq"], 29 if width == 4096 else 2)
        for step, _, n in self.geom:
            info = {}
            preflight, _ = lib.kernels(cfg, self.geom, step, 0, info)
            rec = preflight(*self.prep(n))
            self.assertTrue(rec["complete"])
            self.assertEqual(rec["full"], {"C": [], "Z": []})
            c, z = [rec["calls"][a] for a in ("C", "Z")]
            self.assertEqual([x[0] for x in z[6:14]],
                             ["wup", "act", "wup", "act", "wd", "ar", "wd", "ar"])
            self.assertEqual(z, c[:8]+c[10:12]+c[8:10]+c[12:])
            cut = cfg["layouts"][str(n)]["Z"]
            for role in ("wo", "wup", "act", "wd", "wq", "ar"):
                self.assertEqual([k for name,k in z if name == role],
                                 cut["pieces"]*(2 if role == "ar" else 1))
            self.assertEqual(info["formats"]["changes"], [])
            self.assertEqual(info["roundtrips"], 3)

    def test_gate1_bit_flip_blocks_timing(self):
        lib, cfg = self.engine()
        args = self.prep(7184)
        t = args[0]
        linear = t.nn.functional.linear
        count = []
        def corrupt(x, w):
            y = linear(x, w)
            if list(w.shape) == self.shapes["wup"]:
                count.append(len(x))
                if len(count) == 5:
                    y.view(torch.int16)[0, 0] ^= 1
            return y
        t.nn.functional.linear = corrupt
        session = lib.session(cfg, self.geom, self.geom, 0)
        with patch.object(s.m.screen.base, "burst", side_effect=AssertionError):
            row = session.execute(*args)
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"]["C"], [])
        self.assertIn("up", row["full"]["Z"])
        self.assertEqual(session.passed, 0)

    def test_evidence_and_peak_veto(self):
        lib, cfg = self.engine()
        frames = [dict(step=i, layer=l, rows=n) for i,l,n in self.geom]
        session = lib.session(cfg, frames, self.geom, 0)
        rows = [dict(session.execute(*self.prep(frame["rows"])), **frame) for frame in session]
        self.assertEqual(len(rows), 8)
        for row in rows[4:]:
            for sample in row["samples"]:
                for arm, rec in sample["values"].items():
                    rec.update(peak=100, burst_ms=60 if arm == "C" else 54,
                               wall_ms=61 if arm == "C" else 55)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            def review():
                for rank in range(4):
                    doc = dict(rank=rank, physical=rank+2, config=cfg, frames=deepcopy(rows))
                    for f in doc["frames"]:
                        f["chain32"].update(rank=rank, physical=rank+2)
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs, "private"):
                    return lib.review(out, cfg)
            ok = review()
            self.assertEqual(ok["exact_chain_checks"], 2272)
            self.assertEqual(ok["comparison"], "goz_issue61_vs_goz")
            self.assertEqual(ok["eligible_for_holdout"], {"Z":True})
            self.assertFalse(ok["formal"] or ok["q64_measured"] or ok["model_claim"])
            rows[4]["samples"][12]["values"]["Z"]["peak"] += 1
            self.assertEqual(review()["eligible_for_holdout"], {"Z":False})
            rows[0]["calls"]["Z"][8][0] = "wd"
            with self.assertRaisesRegex(RuntimeError, "preflight"):
                review()

    def test_reject_unbound_policy_and_source(self):
        lib = s.engine()
        with self.assertRaises(RuntimeError):
            lib.choices("goz", "ou")
        with self.assertRaises(RuntimeError):
            s.source("changed", s.MODE)
        with self.assertRaises(RuntimeError):
            s.schedule({"pieces":[2304, 2384, 2576], "policy":s.NAMES["Z"]})


if __name__ == "__main__":
    unittest.main()
