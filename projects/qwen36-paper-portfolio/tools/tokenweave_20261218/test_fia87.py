"""S87 synthetic CPU checks of the exact TND mapping and negative decisions."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t
import fia87 as f
from test_fia82 import body, Clock


REF = "1"*64


def sample(native=0, stop=None, wall=500000, device=500000):
    blocks = []
    items = [dict(sha256=REF, nonfinite=0, rows=[0]*25)]
    if native is not None or stop is not None:
        items.append(dict(sha256="2"*64, nonfinite=0, rows=[0]*22+[1, 2, 0]))
    for i in range(128):
        names = ["native", "v2"] if i%4 in (0, 3) else ["v2", "native"]
        batch = []
        for m in names:
            v2 = m == "v2"
            ids = [0]*68
            if (v2 and stop == i) or (not v2 and native == i):
                ids[0 if v2 else 67] = 1
            batch.append(dict(mode=m, api=f.API[m], options=deepcopy(f.V2 if v2 else f.base.KW),
                              fia_calls=68, ids=ids, ns=[1]*4+[device if v2 else 500000]*64,
                              wall_ns=(wall if v2 else 500000)*64))
        blocks.append(batch)
        if stop == i:
            break
    return blocks, items, REF


def record(*args):
    blocks, items, ref = args
    return dict(rank=1, physical=3, logical=0, manifest=f.CAPTURE[1], owner=f.OWNER,
                role="Aobs", layer=3, step=824, kv_rows=2*sum(f.base.LENGTHS),
                reference=ref, blocks=blocks, scores=items, source=f.source(), sources=f.PINS,
                plan=f.PLAN, args=f.base.KW, args_sha256=f.args_digest(), torch="2.10.0+cpu",
                torch_npu="2.10.0.post7", package="2.10.0.post7", summary=f.summarize(*args))


class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old)

    def test_exact_mapping_and_same_storage(self):
        src = body()
        out = f.translate(src)
        for k in ("key", "query", "value", "block_table", "atten_mask"):
            self.assertIs(src[k], out[k])
        self.assertEqual(f.options(out), dict(
            actual_seq_qlen=list(range(2, 25, 2))+[25], actual_seq_kvlen=f.base.LENGTHS,
            block_size=128, num_query_heads=6, num_key_value_heads=1, softmax_scale=0.0625,
            input_layout="TND", sparse_mode=3, inner_precise=0,
            pre_tokens=2147483647, next_tokens=2147483647, learnable_sink=None,
            return_softmax_lse=False))

    def test_distinct_operators_and_counters_in_both_orders(self):
        seen = []
        def native(**kw):
            self.assertEqual(f.options(kw), f.base.KW)
            seen.append("native")
            return kw["query"].clone(), None
        def v2(**kw):
            self.assertEqual(f.options(kw), f.V2)
            seen.append("v2")
            x = kw["query"].clone()
            x[22, 3, 5] = float("nan")
            return x, None
        api = SimpleNamespace(npu_fused_infer_attention_score=native,
                              npu_fused_infer_attention_score_v2=v2)
        ops = f.bind(api)
        src = body()
        store = []
        for i in range(4):
            expected = ["native", "v2"] if i in (0, 3) else ["v2", "native"]
            self.assertEqual(f.order(i), expected)
            for m in expected:
                seen.clear()
                with patch.object(t, "npu", Clock(), create=True), patch.dict(f.PLAN, warm=1, reps=2), \
                        patch.object(f, "perf_counter_ns", side_effect=[1000, 1301000]):
                    item = f.invoke(t, ops, src, m, src["query"], store)
                self.assertEqual(seen, [m]*3)
                self.assertEqual(item["api"], f.API[m])
                self.assertEqual(item["ns"], [520000]*3)
                self.assertEqual(item["wall_ns"], 1300000)
                self.assertEqual(item["ids"], [int(m == "v2")]*3)
        self.assertEqual(store[1]["nonfinite"], 1)
        self.assertEqual(store[1]["rows"], [0]*22+[1, 0, 0])
        api.npu_fused_infer_attention_score_v2 = native
        with self.assertRaisesRegex(ValueError, "aliased FIA"):
            f.bind(api)

    def test_invalid_args_and_alias_fail(self):
        src = body()
        ops = {"v2": lambda **kw: (kw["query"], None)}
        with patch.object(t, "npu", Clock(), create=True), patch.dict(f.PLAN, warm=1, reps=2):
            for bad in (src, dict(src, num_heads=1), dict(src, block_size=896)):
                with self.assertRaises(ValueError):
                    f.invoke(t, ops, bad, "v2", src["query"], [])


class Gate(unittest.TestCase):
    def test_complete_replay_and_strict_clocks(self):
        for wall, device, exact in ((525000, 525000, True), (525001, 500000, False),
                                    (500000, 525001, False)):
            args = sample(wall=wall, device=device)
            saved = deepcopy(args)
            out = f.summarize(*args)
            self.assertEqual(saved, args)
            self.assertEqual(out["exact"], exact)
            self.assertTrue(out["native_drift_reproduced"])
            self.assertEqual(out["arms"]["v2"]["paired_device_ratio"], device/500000)
            self.assertEqual(out["arms"]["v2"]["paired_wall_ratio"], wall/500000)
            self.assertEqual(out["arms"]["v2"]["fia_calls"], 8704)
            self.assertEqual(out["arms"]["native"]["different_from_capture"], 1)
            for key in ("formal", "numerical_gate_passed", "throughput_claim", "drift_resolved"):
                self.assertFalse(out[key])

    def test_native_must_vary_and_remain_finite(self):
        out = f.summarize(*sample(native=None))
        self.assertFalse(out["exact"] or out["native_drift_reproduced"])
        args = sample()
        args[1][1]["nonfinite"] = 1
        self.assertFalse(f.summarize(*args)["exact"])

    def test_warm_failure_stops_after_both_calls(self):
        for i in (0, 1, 2, 127):
            record_data = record(*sample(stop=i))
            out = f.round_trip(record_data)["summary"]
            self.assertFalse(out["exact"])
            self.assertEqual(out["arms"]["v2"]["rejected_block"], i)
            for arm in out["arms"].values():
                self.assertEqual(arm["calls"], (i+1)*68)
            self.assertEqual(out["arms"]["v2"]["changed_slot11"], 3)

    def test_reject_tampering_binding_early_and_late_stop(self):
        for edit in (lambda b: b[0].reverse(), lambda b: b[0].pop(), lambda b: b[0].append(b[0][1]),
                     lambda b: b.pop(), lambda b: b.clear(), lambda b: b.append(b[1]),
                     lambda b: b[1][0]["ids"].pop(), lambda b: b[1][0]["ns"].__setitem__(0, 0),
                     lambda b: b[0][1].update(options=f.base.KW), lambda b: b[1][0].update(wall_ns=0),
                     lambda b: b[0][0].update(api=f.API["v2"]), lambda b: b[0][1].update(fia_calls=69)):
            args = sample(stop=2)
            edit(args[0])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                f.summarize(*args)

    def test_runtime_pins_and_json_roundtrip(self):
        data = record(*sample())
        self.assertEqual(f.round_trip(data), data)
        for key in ("source", "plan", "manifest", "package", "torch", "torch_npu", "physical", "summary"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.audit(dict(data, **{key: "wrong"}))
        with patch.object(f.prev, "source", return_value="0"*64), self.assertRaises(ValueError):
            f.verify()

    def test_cli_inspect_and_terminal_codes(self):
        def cli(args, status=0):
            with patch.object(sys, "argv", ["fia87.py"]+args), redirect_stdout(StringIO()) as buf, \
                    self.assertRaises(SystemExit) as result:
                f.main()
            self.assertEqual(result.exception.code, status)
            return json.loads(buf.getvalue())
        self.assertEqual(cli(["--inspect"])["plan"], f.PLAN)
        for stop, status in ((1, 2), (None, 0)):
            receipt = record(*sample(stop=stop))
            with patch.object(f, "run", return_value=receipt):
                raw = cli(["--rank", "1", "dummy", f.CAPTURE[1]], status)
            with patch.object(Path, "is_file", return_value=True), \
                    patch.object(Path, "is_symlink", return_value=False), \
                    patch.object(Path, "read_bytes", return_value=json.dumps(raw).encode()), \
                    patch.object(f, "verify"), patch.object(f, "source", return_value=raw["source"]), \
                    patch.object(f, "run") as run:
                for option in ("--audit", "--inspect"):
                    self.assertEqual(cli([option, "receipt.json"]), receipt["summary"])
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
