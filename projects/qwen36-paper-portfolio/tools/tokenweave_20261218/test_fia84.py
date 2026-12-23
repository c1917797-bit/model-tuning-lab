"""S84 CPU fixtures only. No NPU results or captured data."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch as t
import fia84 as f
from test_fia82 import Clock, body


MODES = ("native", "head6", "request6", "head3", "request3", "head2", "request2")
WIDTH = (6, 6, 6, 3, 3, 2, 2)
REF = "1" * 64


def rows(body):
    """Decode request, original head, visible endpoint and original row from a packed batch."""
    ends = body["actual_seq_lengths"]
    kv = body["actual_seq_lengths_kv"]
    q = body["query"]
    assert len(ends) == len(kv) == len(body["block_table"])
    assert ends[-1] == len(q)
    records = []
    for i, (a, b) in enumerate(zip([0]+ends[:-1], ends)):
        slot = int(body["block_table"][i, 0])//266
        for row in range(a, b):
            for h in range(body["num_heads"]):
                # Our fixture encodes the original token and head into Q.
                source, head = divmod(int(q[row, h, 0]), 6)
                records.append((slot, head, kv[i]-b+row, source))
    return records


class Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old)

    def test_exact_effective_kv_and_order(self):
        src = body()
        before = {k: (v.clone(), v._version) for k, v in src.items() if t.is_tensor(v)}
        original = rows(src)
        self.assertEqual(len(set(original)), 150)
        for mode, w in zip(MODES, WIDTH):
            with self.subTest(mode=mode):
                spec = f.prepare(t, src, mode)
                f.check_groups(t, src, mode, spec)
                seen = []

                def op(**kw):
                    for key in ("key", "value", "atten_mask"):
                        self.assertIs(kw[key], src[key])
                    self.assertEqual(kw["num_key_value_heads"], 1)
                    self.assertEqual((kw["input_layout"], kw["sparse_mode"], kw["block_size"]),
                                     ("TND", 3, 128))
                    self.assertEqual(kw["scale"], 0.0625)
                    first = len(seen) * w
                    got = rows(kw)
                    expected = [r for r in original if first <= r[1] < first+w]
                    if mode.startswith("head"):
                        expected.sort(key=lambda r: (r[1], r[0], r[3]))
                    if mode.startswith("request"):
                        expected.sort(key=lambda r: (r[0], r[1], r[3]))
                    self.assertEqual(got, expected)
                    if mode != "native":
                        self.assertEqual(kw["num_heads"], 1)
                        self.assertEqual(kw["query"].shape, (25*w, 1, 256))
                        self.assertEqual(kw["block_table"].shape, (13*w, 266))
                        for i, j in enumerate(kw["actual_seq_lengths"]):
                            self.assertTrue(t.equal(kw["block_table"][i], src["block_table"][got[j-1][0]]))
                        self.assertEqual(kw["block_table"].numel()*4, spec["table_bytes"])
                        self.assertLessEqual(spec["table_bytes"], 82992)
                    seen.append(got)
                    return kw["query"].clone(), None

                y, parts, _ = f.submit(t, op, src, spec)
                self.assertEqual(len(parts), 6//w)
                self.assertEqual(sorted(sum(seen, [])), sorted(original))
                self.assertTrue(t.equal(y.view(t.int16), src["query"].view(t.int16)))
                self.assertEqual(int(y[-1, -1, 1].view(t.int16)), -32768)
                for k, (value, version) in before.items():
                    self.assertTrue(t.equal(value, src[k]))
                    self.assertEqual(version, src[k]._version)

    def test_inverse_uses_current_fia_results_and_mutable_inputs(self):
        src = body()
        for mode in MODES[1:]:
            spec = f.prepare(t, src, mode)
            def op(**kw):
                return kw["query"] + 3, None
            initial = f.submit(t, op, src, spec)[0]
            src["query"][:, :, 2].add_(1)
            src["block_table"][:, 2].add_(7)
            f.check_groups(t, src, mode, spec)
            result = f.submit(t, op, src, spec)[0]
            self.assertTrue(t.equal(result, src["query"]+3))
            self.assertFalse(t.equal(initial, result))

    def test_reject_wrong_abi_or_index(self):
        src = body()
        for k, val in (("num_heads", 5), ("num_key_value_heads", 2), ("sparse_mode", 0),
                       ("actual_seq_lengths", list(range(1, 26, 2))),
                       ("actual_seq_lengths_kv", [0]+f.base.LENGTHS[1:]),
                       ("block_table", src["block_table"][:12]), ("query", src["query"][:, :5])):
            with self.subTest(k=k), self.assertRaises(ValueError):
                f.prepare(t, dict(src, **{k: val}), "head6")
        with self.assertRaises(ValueError):
            f.describe("request4")
        for edit in (lambda s: s["page_rows"].fill_(0), lambda s: s["undo"].fill_(0),
                     lambda s: s["gather"][0].fill_(0), lambda s: s["ends"].reverse(),
                     lambda s: s["kv"].reverse()):
            spec = f.prepare(t, src, "request6")
            edit(spec)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                f.check_groups(t, src, "request6", spec)

    def test_invoke_restored_row_error_and_clocks(self):
        src = body()
        for mode, w in zip(MODES, WIDTH):
            spec = f.prepare(t, src, mode)
            clock = Clock()
            def op(**kw):
                y = kw["query"].clone()
                y[:, :, 1][y[:, :, 0] == 22*6+5] = float("nan")
                return y, None
            with patch.object(t, "npu", clock, create=True), patch.dict(f.PLAN, warm=1, reps=2), \
                    patch.object(f, "perf_counter_ns", side_effect=[1000, 1301000]):
                store = []
                item = f.invoke(t, op, src, mode, spec, src["query"], store)
                self.assertEqual(item["ids"], [0, 0, 0])
                self.assertEqual(store[0]["nonfinite"], 1)
                self.assertEqual(store[0]["rows"], [0]*22+[1, 0, 0])
                self.assertEqual(item["fia_calls"], 3*(6//w))
                self.assertEqual(item["wall_ns"], 1300000)
                self.assertEqual(item["ns"], [520000]*3)
                self.assertEqual(clock.syncs, 2)

    def test_alias_or_dtype_wrong(self):
        src = body()
        spec = f.prepare(t, src, "head6")
        with patch.object(t, "npu", Clock(), create=True), patch.dict(f.PLAN, warm=1, reps=2):
            for op in (lambda **kw: (kw["query"], None), lambda **kw: (kw["query"].float(), None)):
                with self.assertRaises(ValueError):
                    f.invoke(t, op, src, "head6", spec, src["query"], [])


def trials(failures=None):
    failures = failures or {}
    items = [dict(sha256=REF, nonfinite=0, rows=[0]*25)]
    if failures:
        items.append(dict(sha256="2"*64, nonfinite=0, rows=[0]*22+[1, 2, 0]))
    blocks, alive = [], list(MODES)
    for i in range(128):
        j = i % len(alive)
        batch = []
        for m in alive[j:]+alive[:j]:
            ids = [0]*68
            k = MODES.index(m)
            if m in failures and failures[m][0] == i:
                ids[failures[m][1]] = 1
                if m != "native":
                    alive.remove(m)
            batch.append(dict(mode=m, ids=ids, geometry=f.geometry(m), fia_calls=68*(6//WIDTH[k]),
                              ns=[1]*4+[500000+1000*k+10*i]*64,
                              wall_ns=(510000+3000*k+20*i)*64))
        blocks.append(batch)
        if alive == ["native"]:
            break
    return blocks, items, REF


def record(*args):
    blocks, scores, ref = args
    return dict(rank=1, physical=3, logical=0, manifest=f.CAPTURE[1], owner=f.OWNER,
                role="Aobs", layer=3, step=824, kv_rows=2*sum(f.base.LENGTHS),
                reference=ref, blocks=blocks, scores=scores, source=f.source(), sources=f.PINS,
                plan=f.PLAN, args=f.base.KW, args_sha256=f.args_digest(), torch="cpu",
                torch_npu="mock", summary=f.summarize(*args))


class Receipt(unittest.TestCase):
    def test_original_and_json_recheck_full_and_rejected(self):
        for failures in ({}, {m: (0, 0) for m in MODES[1:]}, dict(native=(0, 3))):
            data = record(*trials(failures))
            saved = deepcopy(data)
            self.assertEqual(f.round_trip(data), saved)
            self.assertEqual(f.audit(json.loads(json.dumps(data))), saved["summary"])
            self.assertEqual(saved, data)
            self.assertEqual(saved["summary"]["exact"], not failures)
            for key in ("formal", "numerical_gate_passed", "throughput_claim", "drift_resolved"):
                self.assertFalse(saved["summary"][key])
        data["blocks"][0][0]["geometry"]["heads"][0] = (0, 6)
        with self.assertRaisesRegex(ValueError, "JSON round trip"):
            f.round_trip(data)

    def test_long_paired_clocks_and_call_counts(self):
        out = f.summarize(*trials(dict(native=(0, 3))))
        self.assertFalse(out["exact"])
        for j, mode in enumerate(MODES):
            arm = out["arms"][mode]
            self.assertEqual(arm["calls"], 8704)
            self.assertEqual(arm["fia_calls"], 8704*(6//WIDTH[j]))
            self.assertEqual(arm["paired_extra_device_us"], j)
            self.assertEqual(arm["paired_extra_wall_us"], 3*j)
            self.assertAlmostEqual(arm["median_device_us"], 500+j+0.635)
            self.assertAlmostEqual(arm["median_wall_us"], 510+3*j+1.27)
            self.assertTrue(arm["observed_native_variation"])
            self.assertEqual(arm["full_screen_exact"], j != 0)

    def test_first_failed_block_even_warmup_and_native_control(self):
        failures = {mode: (j % 3, 0 if j%2 else 67) for j, mode in enumerate(MODES[1:])}
        failures["native"] = (1, 2)
        args = trials(failures)
        args[1][1]["nonfinite"] = 1
        out = f.summarize(*args)
        self.assertFalse(out["exact"])
        self.assertEqual(out["arms"]["native"]["calls"], 3*68)
        for mode in MODES[1:]:
            arm = out["arms"][mode]
            n = failures[mode][0]
            self.assertEqual(arm["calls"], (n+1)*68)
            self.assertEqual(arm["nonfinite_calls"], 1)
            self.assertEqual(arm["rejected_block"], n)
            self.assertEqual(arm["matched_native_differences"], int(n >= 1))
            self.assertEqual(arm["changed_slot11"], 3)

    def test_reject_wrong_order_geometry_or_clocks(self):
        for edit in (lambda b: b[0].reverse(), lambda b: b[0].pop(), lambda b: b[0].append(b[0][1]),
                     lambda b: b[1].append(b[0][1]), lambda b: b.pop(), lambda b: b.clear(),
                     lambda b: b[1][0]["ids"].pop(), lambda b: b[1][0]["ns"].__setitem__(0, 0),
                     lambda b: b[0][0]["ids"].__setitem__(1, True),
                     lambda b: b[1][0].update(wall_ns=0), lambda b: b[0][2].update(fia_calls=69),
                     lambda b: b[0][2]["geometry"].update(pin="0"*64),
                     lambda b: b[0][3]["geometry"]["heads"].reverse()):
            args = trials({mode: (j % 3, 0) for j, mode in enumerate(MODES[1:])})
            edit(args[0])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                f.summarize(*args)
        blocks, items, ref = trials({m: (0, 1) for m in MODES[1:]})
        blocks.append([blocks[0][0]])
        with self.assertRaisesRegex(ValueError, "late stop"):
            f.summarize(blocks, items, ref)

    def test_source_pins_rank_and_plan(self):
        data = record(*trials({m: (0, 0) for m in MODES[1:]}))
        for key in ("owner", "manifest", "plan", "args", "summary", "source", "rank", "physical"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.audit(dict(data, **{key: "wrong"}))
        with patch.object(f.prev, "source", return_value="0"*64), self.assertRaises(ValueError):
            f.verify()

    def test_cli_inspect_run_readback_and_exit_codes(self):
        def cli(args, status=0):
            with patch.object(sys, "argv", ["fia84.py"]+args), redirect_stdout(StringIO()) as buf, \
                    self.assertRaises(SystemExit) as result:
                f.main()
            self.assertEqual(result.exception.code, status)
            return json.loads(buf.getvalue())
        with patch.object(f, "run") as run:
            self.assertEqual(cli(["--inspect"])["plan"], f.PLAN)
            run.assert_not_called()
        for failures, status in (({m: (0, 0) for m in MODES[1:]}, 2), ({}, 0)):
            receipt = record(*trials(failures))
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
