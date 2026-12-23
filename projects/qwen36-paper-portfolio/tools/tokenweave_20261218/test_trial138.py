"""S138 CPU functional checks. No service or device measurement."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import test_lane88 as fixture
import trial138 as s


class Test138(unittest.TestCase):
    setUpClass = classmethod(fixture.Lane.setUpClass.__func__)
    setUp = fixture.Lane.setUp
    prep = fixture.Lane.prep

    def engine(self, ordinary=False):
        lib = s.engine()
        names = lib.choices("goz", s.MODE)
        # The CPU fixture uses a 5-wide Q projection with the selected
        # policy of either a 3584-wide QKV or a 4096-wide QKVZ.
        lib.weights = lambda n: s.j.select37.weights((3584 if ordinary else 4096) if n == 5 else n)
        saved = lib.spec
        def spec_with_width(src, policies, width):
            self.assertEqual(width, 5)
            return saved(src, policies, 3584 if ordinary else 4096)
        lib.spec = spec_with_width
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        cfg = lib.configure(self.prev, self.geom, table, names, None)
        self.assertEqual(cfg["pin"], s.j.identity({k: v for k, v in cfg.items() if k != "pin"}))
        self.assertFalse(cfg["same_weights"])
        self.assertEqual(cfg["extra_down_bytes_per_edge"], 44564480)
        self.assertEqual(cfg["ar_pieces"], {"C": 6, "Z": 6})
        return lib, cfg

    def test_packing(self):
        for ordinary in (True, False):
            lib, cfg = self.engine(ordinary)
            for step, _, n in self.geom:
                args = self.prep(n)
                info = {}
                r = lib.kernels(cfg, self.geom, step, 0, info)[0](*args)
                self.assertEqual(r["full"], {"C": [], "Z": []})
                self.assertTrue(r["complete"])
                self.assertEqual(info["roundtrips"], 3 if ordinary else 4)
                self.assertEqual(info["formats"]["changes"], ["wd"])
                for side in ("C", "Z"):
                    self.assertEqual(info["formats"]["actual"][side]["wq"], 2 if ordinary else 29)
                self.assertTrue(all(self.fake.get_npu_format(args[2][k]) == 2 for k in lib.KEYS.values()))

    def test_reject_down_drift(self):
        lib, cfg = self.engine()
        args = self.prep(7184)
        linear = args[0].nn.functional.linear
        def corrupt(x, w):
            y = linear(x, w)
            if list(w.shape) == self.shapes["wd"] and self.fake.get_npu_format(w) == 29:
                y.view(torch.int16)[0, 0] ^= 1
            return y
        args[0].nn.functional.linear = corrupt
        session = lib.session(cfg, self.geom, self.geom, 0)
        with patch.object(s.m.screen.base, "burst", side_effect=AssertionError):
            r = session.execute(*args)
        self.assertFalse(r.get("complete"))
        self.assertEqual(r["full"]["C"], [])
        self.assertTrue(r["full"]["Z"])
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
            self.assertEqual(doc["candidate"], "trial138")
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
