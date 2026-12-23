"""CPU-only tests for contiguous query-head grouping. No device conclusions."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t

import fia82 as f
import recover82 as repair


MODES = ("native", "h3", "h2", "h1")
WIDTHS = (6, 3, 2, 1)
REF = "1" * 64


def body():
    q = t.arange(25*6*512).reshape(25, 6, 512).remainder(251).bfloat16()[:, :, ::2]
    q[:, :, 0] = t.arange(150).reshape(25, 6).bfloat16()
    q[-1, -1, 1] = -0.0
    table = t.arange(13*266, dtype=t.int32).reshape(13, 266)
    pages = t.zeros(3, 2, 128, 256, dtype=t.bfloat16)
    return dict(deepcopy(f.base.KW), query=q, block_table=table, key=pages[:, 0],
                value=pages[:, 1], atten_mask=t.ones(4, 4, dtype=t.bool).triu_(1))


class Clock:
    def __init__(self):
        self.syncs = 0

    def current_stream(self):
        return self

    def synchronize(self):
        self.syncs += 1

    def Event(self, enable_timing):
        return SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 0.52)


class HeadGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old)

    def test_logical_rows_and_shared_kv(self):
        original = body()
        before = {k: (v.clone(), v._version) for k,v in original.items() if t.is_tensor(v)}
        for mode, w in zip(MODES, WIDTHS):
            with self.subTest(mode=mode):
                f.check_groups(t, original, mode)
                seen = []

                def op(**args):
                    q = args["query"]
                    self.assertEqual(args["num_heads"], w)
                    self.assertEqual(tuple(q.shape), (25, w, 256))
                    self.assertEqual(args["num_key_value_heads"], 1)
                    self.assertEqual(args["actual_seq_lengths"], list(range(2, 25, 2))+[25])
                    self.assertEqual(args["actual_seq_lengths_kv"], f.base.LENGTHS)
                    for k in set(original)-{"query", "num_heads"}:
                        self.assertIs(args[k], original[k])
                    if w == 6:
                        self.assertIs(q, original["query"])
                    else:
                        self.assertTrue(q.is_contiguous())
                    first = len(seen)*w
                    self.assertTrue(t.equal(q.view(t.int16),
                                            original["query"][:, first:first+w, :].view(t.int16)))
                    seen.append(q)
                    return q.clone(), None

                got, _, _ = f.submit(t, op, original, mode)
                self.assertEqual(len(seen), 6//w)
                self.assertTrue(t.equal(got.view(t.int16), original["query"].view(t.int16)))
                self.assertEqual(int(got[-1, -1, 1].view(t.int16)), -32768)
                for k, (value, version) in before.items():
                    self.assertTrue(t.equal(value, original[k]))
                    self.assertEqual(version, original[k]._version)

    def test_reject_bad_shape_metadata_and_missing_head(self):
        src = body()
        for k, v in (("num_heads", 5), ("num_key_value_heads", 2), ("sparse_mode", 0),
                     ("actual_seq_lengths", list(range(1, 26, 2))),
                     ("actual_seq_lengths_kv", [0]+f.base.LENGTHS[1:]),
                     ("block_table", src["block_table"][:12]), ("query", src["query"][:, :5])):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "layout"):
                f.check_groups(t, dict(src, **{k: v}), "h3")
        with self.assertRaises(ValueError):
            f.groups(src, "h4")
        broken = f.groups(src, "h3")[0]
        with patch.object(f, "groups", return_value=(broken, broken)):
            with self.assertRaisesRegex(ValueError, "query changed"):
                f.check_groups(t, src, "h3")

    def test_capture_block_includes_warmup_and_nonfinite(self):
        src = body()
        for mode, w in zip(MODES, WIDTHS):
            clock = Clock()
            used = []

            def op(**args):
                y = args["query"].clone()
                if len(used) == 6//w-1:
                    y[22, -1, 1] = float("nan")
                used.append(args)
                return y, None

            with patch.object(t, "npu", clock, create=True), patch.dict(f.PLAN, warm=1, reps=2), \
                    patch.object(f, "perf_counter_ns", side_effect=[1000, 1301000]):
                store = []
                out = f.invoke(t, op, src, mode, src["query"], store)
                self.assertEqual(out["ids"], [0, 1, 1])
                self.assertEqual(store[0]["nonfinite"], 1)
                self.assertEqual(store[0]["rows"], [0]*22+[1, 0, 0])
                self.assertEqual(store[1]["rows"], [0]*25)
                self.assertEqual(out["ns"], [520000]*3)
                self.assertEqual(out["wall_ns"], 1300000)
                self.assertEqual(out["fia_calls"], len(used))
                self.assertEqual(len(used), 3*(6//w))
                self.assertEqual(clock.syncs, 2)

    def test_aliased_or_wrong_dtype_result_rejected(self):
        src = body()
        with patch.object(t, "npu", Clock(), create=True), patch.dict(f.PLAN, warm=1, reps=2):
            for op in (lambda **kw: (kw["query"], None),
                       lambda **kw: (kw["query"].float(), None)):
                with self.assertRaises(ValueError):
                    f.invoke(t, op, src, "h2", src["query"], [])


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
            w = WIDTHS[k]
            if m in failures and failures[m][0] == i:
                ids[failures[m][1]] = 1
                if m != "native":
                    alive.remove(m)
            batch.append(dict(mode=m, ids=ids, heads=[(x, x+w) for x in range(0, 6, w)],
                              fia_calls=68*(6//w), ns=[1]*4+[500000+1000*k+10*i]*64,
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
    def test_uninformative_native_not_success_and_paired_clock_units(self):
        args = trials()
        before = deepcopy(args)
        summary = f.summarize(*args)
        self.assertEqual(before, args)
        self.assertTrue(summary["exact"])
        for field in ("numerical_gate_passed", "drift_resolved", "formal", "throughput_claim"):
            self.assertFalse(summary[field])
        for j, mode in enumerate(MODES):
            arm = summary["arms"][mode]
            self.assertEqual(arm["calls"], 8704)
            self.assertEqual(arm["fia_calls"], 8704*(6//WIDTHS[j]))
            self.assertEqual(arm["paired_extra_device_us"], j)
            self.assertEqual(arm["paired_extra_wall_us"], 3*j)
            self.assertAlmostEqual(arm["median_device_us"], 500+j+0.635)
            self.assertAlmostEqual(arm["median_wall_us"], 510+3*j+1.27)
            self.assertTrue(arm["full_screen_exact"])
            self.assertFalse(arm["observed_native_variation"])

    def test_staged_stop_with_native_control(self):
        args = trials(dict(h1=(0, 0), h2=(1, 67), h3=(2, 4), native=(1, 1)))
        blocks, scores, ref = args
        scores[1]["nonfinite"] = 1
        self.assertEqual([[r["mode"] for r in b] for b in blocks],
                         [list(MODES), ["h3", "h2", "native"], ["native", "h3"]])
        out = f.summarize(*args)
        self.assertFalse(out["exact"])
        for m, n in zip(MODES, (3, 3, 2, 1)):
            arm = out["arms"][m]
            self.assertEqual(arm["calls"], n*68)
            self.assertEqual(arm["nonfinite_calls"], 1)
            self.assertEqual(arm["changed_slot11"], 3)
            self.assertEqual(arm["observed_native_variation"], n >= 2)
            self.assertEqual(arm["rejected_block"], n-1 if m != "native" else None)
            self.assertFalse(arm["full_screen_exact"])

    def test_native_variation_alone_does_not_stop_or_grant_credit(self):
        out = f.summarize(*trials(dict(native=(0, 3))))
        self.assertFalse(out["exact"] or out["drift_resolved"])
        arm = out["arms"]["h2"]
        self.assertTrue(arm["full_screen_exact"] and arm["observed_native_variation"])
        self.assertEqual(arm["matched_native_differences"], 1)

    def test_audit_and_inspect(self):
        data = record(*trials({m: (0, 0) for m in MODES[1:]}))
        self.assertEqual(f.audit(data), data["summary"])
        for key in ("owner", "manifest", "plan", "args", "summary", "source", "rank", "physical"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.audit(dict(data, **{key: "wrong"}))
        with patch.object(f.prev, "source", return_value="0"*64), self.assertRaises(ValueError):
            f.verify()
        with patch.object(sys, "argv", ["fia82.py", "--inspect"]), patch.object(f, "run") as run:
            with redirect_stdout(StringIO()) as buf, self.assertRaises(SystemExit) as result:
                f.main()
            self.assertEqual(result.exception.code, 0)
            self.assertEqual(json.loads(buf.getvalue())["plan"], f.PLAN)
            run.assert_not_called()

    def test_recover_json_requires_the_old_rejection(self):
        for failures, status in (({m: (0, 0) for m in MODES[1:]}, 2), ({}, 0)):
            data = record(*trials(failures))
            raw = json.dumps(data).encode()
            with self.assertRaisesRegex(ValueError, "^trial$"):
                f.audit(json.loads(raw))
            with patch.object(f, "run") as run:
                self.assertEqual(repair.audit(raw, 1, status), data["summary"])
                run.assert_not_called()
        with patch.object(f, "audit", return_value=data["summary"]):
            with self.assertRaisesRegex(ValueError, "missing original rejection"):
                repair.audit(raw)
        with patch.object(f, "source", return_value="0"*64):
            with self.assertRaisesRegex(ValueError, "unexpected S82 source"):
                repair.audit(raw)

    def test_recover_refuses_any_other_difference(self):
        data = record(*trials({m: (0, 0) for m in MODES[1:]}))
        raw = json.dumps(data)
        with self.assertRaisesRegex(ValueError, "source or rank"):
            repair.audit(raw, 3, 2)
        with self.assertRaisesRegex(ValueError, "owner exit"):
            repair.audit(raw, 1, 0)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            repair.audit('{"rank": 0, ' + raw[1:])
        for change in (lambda d: d["blocks"][0][2]["heads"].reverse(),
                       lambda d: d["blocks"][0][0]["heads"][0].__setitem__(0, False),
                       lambda d: d["blocks"][0][0]["ns"].__setitem__(0, 0),
                       lambda d: d["blocks"][0][0].update(fia_calls=17),
                       lambda d: d["blocks"][0].pop(),
                       lambda d: d["summary"].update(exact=True),
                       lambda d: d["scores"][1].update(rows=[0]*25),
                       lambda d: d.update(source="0"*64), lambda d: d.update(owner="wrong")):
            broken = json.loads(raw)
            change(broken)
            with self.subTest(change=change), self.assertRaises(ValueError):
                repair.audit(json.dumps(broken), 1, 2)

    def test_reject_incomplete_or_inconsistent_records(self):
        for edit in (lambda b: b[0].reverse(), lambda b: b[0].pop(), lambda b: b[0].append(b[0][1]),
                     lambda b: b[1].append(b[0][-1]), lambda b: b.pop(), lambda b: b.clear(),
                     lambda b: b[1][0]["ids"].pop(), lambda b: b[1][0]["ns"].__setitem__(0, 0),
                     lambda b: b[0][0]["ids"].__setitem__(1, True),
                     lambda b: b[1][0].update(wall_ns=0), lambda b: b[0][2].update(fia_calls=68),
                     lambda b: b[0][1]["heads"].reverse()):
            args = trials(dict(h1=(0, 0), h2=(1, 67), h3=(2, 4)))
            edit(args[0])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                f.summarize(*args)
        blocks, items, ref = trials({m: (0, 1) for m in MODES[1:]})
        blocks.append([blocks[0][0]])
        with self.assertRaisesRegex(ValueError, "late stop"):
            f.summarize(blocks, items, ref)


if __name__ == "__main__":
    unittest.main()
