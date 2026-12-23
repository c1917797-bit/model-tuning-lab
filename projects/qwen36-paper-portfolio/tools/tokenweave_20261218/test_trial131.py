"""S131 CPU functional checks. No service or device measurement."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import test_lane88 as fixture
import trial131 as s


class Test131(unittest.TestCase):
    setUpClass = classmethod(fixture.Lane.setUpClass.__func__)
    setUp = fixture.Lane.setUp
    prep = fixture.Lane.prep

    def engine(self, ordinary=False):
        lib = s.engine()
        names = lib.choices("goz", s.MODE)
        # The CPU fixture uses a 5-wide Q projection with the selected
        # policy of either a 3584-wide QKV or a 4096-wide QKVZ.
        lib.weights = lambda n: s.j.select37.weights((3584 if ordinary else 4096) if n == 5 else n)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        cfg = lib.configure(self.prev, self.geom, table, names, None)
        self.assertEqual(cfg["pin"], s.j.identity({k: v for k, v in cfg.items() if k != "pin"}))
        self.assertTrue(cfg["same_weights"])
        self.assertEqual(cfg["extra_resident_weight_bytes"], 0)
        self.assertEqual(cfg["ar_pieces"], {"C": 6, "Z": 6})
        return lib, cfg

    def test_policies(self):
        lib = s.engine()
        for width, protected in ((3584, {"wd", "wq"}), (4096, {"wd"})):
            spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), s.NAMES, width)
            self.assertEqual(spec["changes"], [])
            self.assertEqual(spec["actual"]["C"], spec["actual"]["Z"])
            self.assertEqual({k for k, fmt in spec["actual"]["Z"].items() if fmt == 2}, protected)
        sizes = s.temporary_bytes(3072)
        self.assertEqual(sizes["unsplit_gate_and_act"]/2**20, 76.5)
        self.assertEqual(sizes["split_gate_and_act"]/2**20, 51)
        with self.assertRaises(RuntimeError):
            s.schedule(dict(policy=s.NAMES["Z"], pieces=[1152, 3072, 1000]))

    def test_bind_and_full_trace(self):
        for ordinary in (True, False):
            lib, cfg = self.engine(ordinary)
            for step, _, n in self.geom:
                args = self.prep(n)
                info = {}
                row = lib.kernels(cfg, self.geom, step, 0, info)[0](*args)
                self.assertEqual(row["full"], {"C": [], "Z": []})
                self.assertTrue(row["complete"])
                self.assertEqual(info["roundtrips"], 2 if ordinary else 3)
                self.assertEqual(info["formats"]["changes"], [])
                self.assertTrue(all(self.fake.get_npu_format(args[2][k]) == 2 for k in lib.KEYS.values()))
                pieces = [1152, 3072, n-4224]
                for key in ("wo", "wd", "wq", "ar", "wup"):
                    expected = ((pieces*2 if key == "ar" else pieces) if key != "wup" else
                                [1152, 1536, 1536, 1536, n-5760])
                    self.assertEqual([x for k, x in row["calls"]["Z"] if k == key], expected)

    def test_subpiece_drift(self):
        lib, cfg = self.engine()
        args = self.prep(7184)
        linear = args[0].nn.functional.linear
        def corrupt(x, w):
            y = linear(x, w)
            if list(w.shape) == self.shapes["wup"] and len(x) == 1536:
                y.view(torch.int16)[0, 0] ^= 1
            return y
        args[0].nn.functional.linear = corrupt
        session = lib.session(cfg, self.geom, self.geom, 0)
        with patch.object(s.m.screen.base, "burst", side_effect=AssertionError):
            row = session.execute(*args)
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"]["C"], [])
        self.assertIn("up", row["full"]["Z"])
        self.assertEqual(session.passed, 0)

    def test_peak_rejection_and_full_audit(self):
        lib, cfg = self.engine()
        frames = [dict(step=i, layer=l, rows=n) for i, l, n in self.geom]
        session = lib.session(cfg, frames, self.geom, 0)
        rows = [dict(session.execute(*self.prep(f["rows"])), **f) for f in session]
        self.assertEqual(len(rows), 8)
        for r in rows[4:]:
            for sample in r["samples"]:
                for arm, rec in sample["values"].items():
                    t = 60 if arm == "C" else 57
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
            self.assertAlmostEqual(doc["sensitivity131"]["clocks"]["wall"]["weighted_ms"], 2.)
            rows[4]["samples"][12]["values"]["Z"]["peak"] += 1
            failed = read()
            self.assertEqual(failed["passed_frames"], 3)
            self.assertFalse(failed["eligible_for_holdout"]["Z"])
            self.assertFalse(failed["screening_passed"])
            rows[1]["calls"]["Z"][6][1] += 1
            with self.assertRaisesRegex(RuntimeError, "preflight"):
                read()


if __name__ == "__main__":
    unittest.main()
