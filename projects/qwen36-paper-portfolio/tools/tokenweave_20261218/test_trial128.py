"""Offline CPU contracts. Synthetic clocks, mocked NPU and HCCL only."""
from copy import deepcopy
from hashlib import sha256
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import test_lane88 as fixture
import trial128 as s


class Test128(unittest.TestCase):
    setUpClass = classmethod(fixture.Lane.setUpClass.__func__)
    setUp = fixture.Lane.setUp
    prep = fixture.Lane.prep

    def test_layout_and_memory(self):
        lib = s.engine()
        src = dict.fromkeys(lib.KEYS.values(), 2)
        for width, changed in ((3584, ["wd", "wq"]), (4096, ["wd"])):
            spec = lib.spec(src, s.NAMES, width)
            self.assertEqual(spec["changes"], changed)
            self.assertEqual(spec["actual"]["C"], {k: 2 if k in changed else 29 for k in src})
            self.assertEqual(spec["actual"]["Z"], dict.fromkeys(src, 29))
            self.assertEqual(spec["packed"], list(src))
        with self.assertRaises(RuntimeError):
            lib.spec(dict(src, wd=29), s.NAMES, 3584)
        with self.assertRaises(ValueError):
            lib.spec(src, s.NAMES, 32)
        self.assertEqual(s.costs()["hypothetical_all_edges"]["total"]/2**20, 8592.5)
        owner = (s.HOME/"trial117_owner.sh").read_bytes()
        self.assertEqual(owner.count(b"trial117.py"), 2)
        self.assertEqual(sha256(owner.replace(b"trial117.py", b"trial128.py")).hexdigest(), s.OWNER)

    def engine(self, width=3584):
        # Only shrink the production band shape to match the CPU fixture.
        ns = dict(vars(s.s))
        exec(inspect.getsource(s.s.pack).replace("[4352,5120]", "[4,4]"), ns)
        with patch.object(s.s, "pack", ns["pack"]):
            lib = s.engine()
        spec = lib.spec
        lib.spec = lambda src, names, w: spec(src, names, width if w == 5 else w)
        names = lib.choices("goz", s.MODE)
        row = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [row]*4 for step, _, _ in self.geom}
        digest = s.j.sha
        def sim(path):
            return s.OWNER if path == s.HOME/"trial128_owner.sh" else digest(path)
        with patch.object(s.j, "sha", sim):
            cfg = lib.configure(self.prev, self.geom, table, names, None)
        self.assertEqual(cfg["pin"], s.j.identity({k: v for k, v in cfg.items() if k != "pin"}))
        self.assertEqual(cfg["sources"]["trial128_owner.sh"], s.OWNER)
        self.assertEqual(cfg["stage"], s.MODE)
        self.assertFalse(cfg["service_eligibility"])
        return lib, cfg

    def test_full_chain(self):
        for width in (3584, 4096):
            lib, cfg = self.engine(width)
            for step, _, n in self.geom:
                args = self.prep(n)
                info = {}
                row = lib.kernels(cfg, self.geom, step, 0, info)[0](*args)
                self.assertEqual(row["full"], {"C": [], "Z": []})
                self.assertTrue(row["complete"])
                self.assertEqual(info["roundtrips"], 4)
                self.assertEqual(info["formats"]["changes"], s.extra(width))
                self.assertTrue(all(self.fake.get_npu_format(args[2][k]) == 2 for k in lib.KEYS.values()))
                pieces = [1152, 3072, n-4224]
                for op in ("wo", "gate0", "gate1", "wd", "wq", "ar"):
                    self.assertEqual([x for k, x in row["calls"]["Z"] if k == op],
                                     pieces*2 if op == "ar" else pieces)

    def test_bad_qkv_stops_before_timing(self):
        lib, cfg = self.engine()
        args = self.prep(7184)
        linear = args[0].nn.functional.linear
        def corrupt(x, w):
            y = linear(x, w)
            if list(w.shape) == self.shapes["wq"] and self.fake.get_npu_format(w) == 29:
                y.view(torch.int16)[0, 0] ^= 1
            return y
        args[0].nn.functional.linear = corrupt
        session = lib.session(cfg, self.geom, self.geom, 0)
        with patch.object(s.m.screen.base, "burst", side_effect=AssertionError):
            row = session.execute(*args)
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"]["C"], [])
        self.assertIn("q", row["full"]["Z"])
        self.assertEqual(session.passed, 0)

    def test_audit_and_stop(self):
        lib, cfg = self.engine()
        frames = [dict(step=i, layer=l, rows=n) for i, l, n in self.geom]
        session = lib.session(cfg, frames, self.geom, 0)
        rows = [dict(session.execute(*self.prep(f["rows"])), **f) for f in session]
        self.assertEqual(len(rows), 8)
        for r in rows[4:]:
            delta = 6 if r["layer"] in (3, 19) else 3
            for sample in r["samples"]:
                for arm, rec in sample["values"].items():
                    t = 60 if arm == "C" else 60-delta
                    rec.update(peak=100, burst_ms=t, wall_ms=t+1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            def read():
                for rank in range(4):
                    doc = dict(rank=rank, physical=rank+2, config=cfg, frames=deepcopy(rows))
                    for row in doc["frames"]:
                        row["chain32"].update(rank=rank, physical=rank+2)
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs, "private"):
                    return lib.review(out, cfg)
            doc = read()
            self.assertEqual(doc["exact_chain_checks"], 2272)
            self.assertTrue(doc["screening_passed"])
            self.assertFalse(doc["formal"] or doc["model_claim"] or doc["service_eligibility"])
            for vals in doc["sensitivity128"]["clocks"].values():
                self.assertAlmostEqual(vals["weighted_ms"], 3.5)
                self.assertAlmostEqual(vals["fraction_of_gap"], 3.5/6.708)
            for rec in rows[4]["samples"]:
                rec["values"]["Z"]["wall_ms"] = 61 - 6*0.26099
            failed = read()
            self.assertEqual(failed["passed_frames"], 3)
            self.assertFalse(failed["eligible_for_holdout"]["Z"])
            self.assertFalse(failed["screening_passed"])
            rows[5]["chain32"]["formats"]["actual"]["Z"]["wd"] = 2
            with self.assertRaisesRegex(RuntimeError, "layout|digest"):
                read()


if __name__ == "__main__":
    unittest.main()
