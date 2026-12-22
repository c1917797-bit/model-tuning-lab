"""S63 synthetic offline checks. No accelerator, true run or performance claims."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import span63 as s
import test_joint41 as fixture


class TestScreen(unittest.TestCase):
    setUpClass = classmethod(fixture.Replay.setUpClass.__func__)

    def setUp(self):
        fixture.Replay.setUp(self)
        def mock_manifest(hold):
            self.assertFalse(hold)
            return dict(rank_sha256={k: s.RANKS[k] for k in ("4", "20")})
        def mock_weight(t, rank, layer, d, cfg):
            self.assertIn(layer, (4, 20))
            return (torch.arange(96).reshape(24, 4)/128).bfloat16()
        for p in (patch.object(s, "manifest", mock_manifest), patch.object(s, "device", mock_weight)):
            p.start()
            self.addCleanup(p.stop)
        self.lib = s.engine()
        self.lib.weights = lambda width: ("wo", "wup", "wq") if width == 5 else s.j.select37.weights(width)
        names = self.lib.choices("goz", s.MODE)
        spec = self.lib.spec(dict.fromkeys(self.lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        self.plan = self.lib.configure(self.prev, self.geom, table, names, None)

    def inputs(self, n):
        args = fixture.Replay.prep(self, n)
        t = args[0]
        linear = t.nn.functional.linear
        def extend(x, w):
            if tuple(w.shape) != (24, 4):
                return linear(x, w)
            t.npu.op("wba", x, 1)
            return torch.nn.functional.linear(x.float(), w.float()).bfloat16()
        t.nn.functional.linear = extend
        return args

    def test_control_and_handoff(self):
        cfg = self.plan
        self.assertEqual(cfg["pin"], s.j.identity({k:v for k, v in cfg.items() if k != "pin"}))
        self.assertTrue(cfg["same_weights"] and cfg["ba_logical"] and cfg["ba_executed"])
        self.assertEqual(cfg["program_sha256"]["C"], cfg["parent_core_sha256"])
        self.assertNotEqual(cfg["effective_program_sha256"]["C"], cfg["parent_core_sha256"])
        self.assertEqual(cfg["effective_program_sha256"]["Z"], cfg["program_sha256"]["Z"])
        for width, count in ((3584, 2), (4096, 3)):
            fmt = self.lib.spec(dict.fromkeys(self.lib.KEYS.values(), 2), s.NAMES, width)
            self.assertEqual(fmt["actual"]["C"], fmt["actual"]["Z"])
            self.assertEqual(len(fmt["packed"]), count)
            self.assertEqual(fmt["actual"]["C"]["wd"], 2)
        for step, layer, n in self.geom:
            info = {}
            preflight, _ = self.lib.kernels(cfg, self.geom, step, 0, info)
            rec = preflight(*self.inputs(n))
            self.assertTrue(rec["complete"])
            self.assertEqual(rec["full"], {"C": [], "Z": []})
            gdn = layer in (3, 19)
            self.assertEqual(info["ba_checks"], 2 if gdn else 0)
            for name in s.NAMES:
                calls = rec["calls"][name]
                ops = [k for k, _ in calls]
                self.assertEqual(ops.count("ar"), 6)
                self.assertEqual(ops[6:18], ["wup", "act", "wd", "ar"]*3)
                if name == "C":
                    expected = ["wq"]*3+["norm2_main", "q_main"]+(["wba_main"] if gdn else [])
                else:
                    expected = ["norm2_side"]+(["wba_side"] if gdn else [])+["wq"]*3+["q_main"]
                self.assertEqual(ops[18:], expected)
                self.assertTrue(all(size == n for k, size in calls if "_" in k))

    def corrupt_ba(self, ordinal):
        args = self.inputs(7184)
        t = args[0]
        linear = t.nn.functional.linear
        count = []
        def corrupt(x, w):
            y = linear(x, w)
            if tuple(w.shape) == (24, 4):
                count.append(len(x))
                if len(count) == ordinal:
                    y.view(torch.int16)[0, 0] ^= 1
            return y
        t.nn.functional.linear = corrupt
        return args

    def test_bad_preflight_blocks_timing(self):
        session = self.lib.session(self.plan, self.geom, self.geom, 0)
        with patch.object(s.m.screen.base, "burst", side_effect=AssertionError):
            row = session.execute(*self.corrupt_ba(3))
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"], {"C": [], "Z": ["ba"]})
        self.assertEqual(session.passed, 0)

    def test_bad_retained_or_timed_ba_rejected(self):
        for ordinal in (8, 1 + 2*s.m.BURST*(s.m.N+1)):
            info = {}
            _, timed = self.lib.kernels(self.plan, self.geom, 17, 0, info)
            row = timed(*self.corrupt_ba(ordinal))
            self.assertFalse(row.get("complete"))
            self.assertNotIn("ba_checks", info)
            if ordinal == 8:
                self.assertEqual(row["trace"]["Z"]["failed"][0], ["ba"])
                self.assertEqual(row["samples"], [])
            else:
                last = row["samples"][-1]
                self.assertEqual(last["values"][last["order"][-1]]["failed"], [["ba"]])

    def test_evidence_and_peak_veto(self):
        lib, cfg = self.lib, self.plan
        frames = [dict(step=i, layer=l, rows=n) for i, l, n in self.geom]
        session = lib.session(cfg, frames, self.geom, 0)
        rows = [dict(session.execute(*self.inputs(frame["rows"])), **frame) for frame in session]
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
            def review(wrong=False):
                for rank in range(4):
                    doc = dict(rank=rank, physical=rank+2, config=cfg, frames=deepcopy(rows))
                    for f in doc["frames"]:
                        f["chain32"].update(rank=rank, physical=rank+2,
                                            consumer63=s.stamp(cfg, rank, f["layer"]))
                    if rank == 3 and wrong:
                        doc["frames"][4]["chain32"]["consumer63"]["weight"] = "0"*64
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs, "private"):
                    return lib.review(out, cfg)
            ok = review()
            self.assertEqual(ok["exact_chain_checks"], 2272)
            self.assertEqual(ok["exact_ba_checks"], 336)
            self.assertEqual(ok["exact_chain_and_ba_checks"], 2608)
            self.assertEqual(ok["comparison"], "goz_bridge63_vs_goz")
            self.assertTrue(ok["screening_passed"] and ok["no_service_credit"])
            self.assertEqual(ok["eligible_for_holdout"], {"Z": True})
            self.assertFalse(ok["formal"] or ok["q64_measured"] or ok["model_claim"])
            with self.assertRaisesRegex(RuntimeError, "BA rank or evidence"):
                review(True)
            rows[4]["chain32"]["ba_checks"] -= 1
            with self.assertRaisesRegex(RuntimeError, "BA rank or evidence"):
                review()
            rows[4]["chain32"]["ba_checks"] += 1
            rows[4]["samples"][12]["values"]["Z"]["peak"] += 1
            self.assertEqual(review()["eligible_for_holdout"], {"Z": False})
            rows[4]["samples"][12]["values"]["Z"]["peak"] -= 1
            for sample in rows[4]["samples"]:
                sample["values"]["Z"]["wall_ms"] = 60
            self.assertFalse(review()["screening_passed"])
            rows[0]["calls"]["Z"][19][0] = "wba_main"
            with self.assertRaisesRegex(RuntimeError, "preflight"):
                review()

    def test_wrong_policy_and_pieces(self):
        with self.assertRaises(RuntimeError):
            self.lib.choices("goz", "issue61")
        with self.assertRaises(RuntimeError):
            s.schedule({"pieces": [2304, 2384, 2576], "policy": s.NAMES["Z"]})


class TestWeights(unittest.TestCase):
    def test_tp4_partition_holdout_and_format(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = bytearray()
            header, mapping, pins, ranks = {}, {}, {}, {}
            shard = root/"test.safetensors"
            for layer in (4, 20, 8, 24):
                pins[layer] = {}
                local = [b""]*4
                for j, part in enumerate(("b", "a")):
                    name = f"model.language_model.layers.{layer}.linear_attn.in_proj_{part}.weight"
                    parts = [bytes([layer*8 + j*4 + r])*(12*5120*2) for r in range(4)]
                    local = [x+y for x, y in zip(local, parts)]
                    raw = b"".join(parts)
                    pins[layer][part] = sha256(raw).hexdigest()
                    mapping[name] = shard.name
                    header[name] = dict(dtype="BF16", shape=[48, 5120],
                                        data_offsets=[len(data), len(data)+len(raw)])
                    data.extend(raw)
                ranks[str(layer)] = [sha256(x).hexdigest() for x in local]
            index = json.dumps(dict(weight_map=mapping)).encode()
            (root/"model.safetensors.index.json").write_bytes(index)
            h = json.dumps(header).encode()
            prefix = len(h).to_bytes(8, "little")+h
            shard.write_bytes(prefix+data)
            with patch.object(s.ba, "MODEL", root), patch.object(s.ba, "INDEX", sha256(index).hexdigest()), \
                    patch.object(s, "WEIGHTS", pins), patch.object(s, "RANKS", ranks), \
                    patch.dict(s.os.environ, {"Q38_BA_FMT": "2"}):
                for held, layers in ((False, ("4", "20")), (True, ("8", "24"))):
                    doc = s.manifest(held)
                    self.assertEqual(doc["rank_sha256"], {k:ranks[k] for k in layers})
                    self.assertEqual(doc["rank_local_order"], ["b", "a"])
                    self.assertTrue(doc["reconstructed"] and not doc["captured"])
                with patch.dict(s.os.environ, {"Q38_BA_FMT": "29"}):
                    with self.assertRaisesRegex(RuntimeError, "BA shard or format"):
                        s.manifest(False)
                # The last byte belongs to held-out layer 24. It must not be
                # consulted by the primary plan.
                data[-1] ^= 1
                shard.write_bytes(prefix+data)
                s.manifest(False)
                with self.assertRaisesRegex(RuntimeError, "weight drift"):
                    s.manifest(True)
                ranks["4"].reverse()
                with self.assertRaisesRegex(RuntimeError, "BA shard or format"):
                    s.manifest(False)


if __name__ == "__main__":
    unittest.main()
