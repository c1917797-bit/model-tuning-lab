"""S77 synthetic CPU checks. No target data, device or service required."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t
import fia77 as f


REF = "1"*64
MODES = ("native", "left", "suffix1", "suffix3", "suffix7")


def endpoints(ends, kv):
    # Under right-aligned causal masking, row j in [a,b) can see through
    # position kv-(b-j), inclusive. Include its slot to detect reordering.
    if len(ends) != len(kv):
        raise ValueError("unpaired sequence bounds")
    return [(slot, size-(b-j)) for slot, (a, b, size) in
            enumerate(zip([0]+ends[:-1], ends, kv)) for j in range(a, b)]


def body():
    q = t.arange(25*6*512).reshape(25, 6, 512).remainder(251).bfloat16()[:, :, ::2]
    q[:, 0, 0] = t.arange(25).bfloat16()
    q[-1, 0, 1] = -0.0
    table = t.arange(13*266, dtype=t.int32).reshape(13, 266)
    pages = t.zeros(3, 2, 128, 256, dtype=t.bfloat16)
    return dict(deepcopy(f.base.KW), query=q, block_table=table, key=pages[:, 0],
                value=pages[:, 1], atten_mask=t.ones(4, 4, dtype=t.bool).triu_(1))


def trials(failures=None):
    """Build the expected rotation independently. Keep the native control alive."""
    failures = failures or {}
    blocks = []
    items = [dict(sha256=REF, nonfinite=0, rows=[0]*25)]
    if failures:
        items.append(dict(sha256="2"*64, nonfinite=0, rows=[0]*22+[2, 1, 0]))
    live = set(MODES)
    for i in range(128):
        order = MODES[i % 5:]+MODES[:i % 5]
        batch = []
        for mode in order:
            if mode not in live:
                continue
            ids = [0]*68
            if mode in failures and failures[mode][0] == i:
                ids[failures[mode][1]] = 1
                if mode != "native":
                    live.remove(mode)
            batch.append(dict(mode=mode, ids=ids, ns=[1]*4+[500000+1000*MODES.index(mode)]*64))
        blocks.append(batch)
        if live == {"native"}:
            break
    return blocks, items, REF


class Padding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old)

    def test_right_aligned_real_rows(self):
        ends = list(range(2, 25, 2))+[25]
        kv = list(f.base.LENGTHS)
        expected = endpoints(ends, kv)
        self.assertEqual(expected[-3:], [(11, 33272), (11, 33273), (12, 33278)])
        for mode, extra in zip(MODES, (0, 1, 1, 3, 7)):
            with self.subTest(mode=mode):
                limits, lengths, keep = f.layout(mode, ends, kv)
                actual = endpoints(limits, lengths)
                self.assertEqual(len(actual), 25+extra)
                self.assertEqual([actual[i] for i in keep], expected)
                if mode == "left":
                    self.assertEqual(limits, ends[:-1]+[26])
                    self.assertEqual(keep, list(range(24))+[25])
                    self.assertEqual(actual[24], (12, 33277))
                    self.assertEqual(lengths, kv)
                else:
                    self.assertEqual(keep, list(range(25)))
                    self.assertEqual(limits, ends+list(range(26, 26+extra)))
                    self.assertEqual(lengths, kv+[kv[-1]]*extra)
        self.assertEqual(ends, f.base.KW["actual_seq_lengths"])
        self.assertEqual(kv, f.base.LENGTHS)

    def test_prepare_preserves_original_bits_and_pages(self):
        original = body()
        before = {k: (v.clone(), v._version) for k,v in original.items() if t.is_tensor(v)}
        for mode, extra in zip(MODES, (0, 1, 1, 3, 7)):
            with self.subTest(mode=mode):
                data, keep = f.prepare(t, original, mode)
                q, table = data["query"], data["block_table"]
                self.assertEqual((q.dtype, tuple(q.shape)), (t.bfloat16, (25+extra, 6, 256)))
                self.assertTrue(t.equal(q[keep].view(t.int16), original["query"].view(t.int16)))
                self.assertEqual(int(q[keep[-1], 0, 1].view(t.int16)), -32768)
                dummy = [j for j in range(len(q)) if j not in keep]
                self.assertEqual(dummy, [24] if mode == "left" else list(range(25, 25+extra)))
                self.assertFalse(t.count_nonzero(q[dummy].view(t.int16)))
                self.assertTrue(t.equal(table[:13], original["block_table"]))
                if mode.startswith("suffix"):
                    self.assertTrue(t.equal(table[13:], original["block_table"][-1:].expand(extra, -1)))
                else:
                    self.assertIs(table, original["block_table"])
                for key in ("key", "value", "atten_mask"):
                    self.assertIs(data[key], original[key])
                self.assertEqual(len(table), len(data["actual_seq_lengths_kv"]))
                for key, (saved, version) in before.items():
                    self.assertTrue(t.equal(original[key], saved))
                    self.assertEqual(original[key]._version, version)

    def test_reject_invalid_geometry(self):
        for mode, ends, kv in (("bad", [2, 3], [4, 4]), ("left", [1], [4]),
                               ("suffix1", [2, 4], [4, 4]), ("left", [1, 2], [4, 4]),
                               ("left", [2, 3], [4, 1]), ("native", [2, 3], [4])):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                f.layout(mode, ends, kv)
        src = body()
        src["block_table"] = src["block_table"][:-1]
        with self.assertRaisesRegex(ValueError, "real row"):
            f.prepare(t, src, "suffix3")

    def test_invoke_excludes_finite_dummy_and_rejects_nonfinite(self):
        src = body()
        class Clock:
            def current_stream(self):
                return self
            def synchronize(self):
                pass
            def Event(self, enable_timing):
                return SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 0.5)
        for mode, at in (("left", 24), ("suffix3", 27)):
            data, keep = f.prepare(t, src, mode)
            def op(**kw):
                y = kw["query"].clone()
                y[at].fill_(dummy)
                return y, None
            with patch.object(t, "npu", Clock(), create=True), patch.dict(f.PLAN, warm=1, reps=2):
                dummy = 10
                store = []
                out = f.invoke(t, op, data, mode, keep, src["query"], store)
                self.assertEqual(out["ids"], [0]*3)
                self.assertEqual(store[0]["rows"], [0]*25)
                dummy = float("nan")
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    f.invoke(t, op, data, mode, keep, src["query"], [])


class Audit(unittest.TestCase):
    def test_verify_and_source_failure(self):
        f.verify()
        with patch.object(f.prev, "source", return_value="0"*64):
            with self.assertRaisesRegex(ValueError, "reader drift"):
                f.verify()
        with patch.object(f.prev, "verify", side_effect=ValueError("old dependency")):
            with self.assertRaisesRegex(ValueError, "old dependency"):
                f.verify()

    def test_complete_order_and_no_credit(self):
        args = trials()
        before = deepcopy(args)
        result = f.summarize(*args)
        self.assertEqual(args, before)
        self.assertTrue(result["exact"])
        self.assertFalse(result["formal"] or result["numerical_gate_passed"] or result["throughput_claim"])
        for j, mode in enumerate(MODES):
            item = result["arms"][mode]
            self.assertEqual(item["calls"], 8704)
            self.assertEqual(item["median_device_us"], 500+j)
            self.assertEqual(f.rotate(j, set(MODES)), list(MODES[j:]+MODES[:j]))

    def test_staggered_stop_and_signed_failure(self):
        args = trials(dict(left=(0, 0), suffix3=(0, 67), suffix7=(1, 1), suffix1=(2, 4)))
        blocks, scores, ref = args
        self.assertEqual([[r["mode"] for r in b] for b in blocks],
                         [list(MODES), ["suffix1", "suffix7", "native"], ["suffix1", "native"]])
        result = f.summarize(*args)
        self.assertFalse(result["exact"])
        for mode, n in zip(MODES, (3, 1, 3, 1, 2)):
            arm = result["arms"][mode]
            self.assertEqual(arm["calls"], n*68)
            self.assertEqual(arm["changed_slot11"], 0 if mode == "native" else 3)
            self.assertEqual(arm["all_exact"], mode == "native")
        data = dict(rank=1, physical=3, logical=0, manifest=f.CAPTURE[1], owner=f.OWNER,
                    role="Aobs", layer=3, step=824, kv_rows=2*sum(f.base.LENGTHS),
                    reference=ref, blocks=blocks, scores=scores, source=f.source(), sources=f.PINS,
                    plan=f.PLAN, args=f.base.KW, args_sha256=f.args_digest(), torch="cpu",
                    torch_npu="mock", summary=result)
        saved = json.loads(json.dumps(data))
        self.assertEqual(f.audit(saved), result)
        saved["summary"]["exact"] = True
        with self.assertRaisesRegex(ValueError, "recomputed result"):
            f.audit(saved)

    def test_native_failure_does_not_remove_control(self):
        blocks, scores, ref = trials(dict(native=(0, 2), left=(0, 6)))
        scores[1]["nonfinite"] = 1
        self.assertEqual(len(blocks), 128)
        out = f.summarize(blocks, scores, ref)["arms"]
        self.assertEqual(out["native"]["nonfinite_calls"], 1)
        self.assertFalse(out["native"]["all_exact"])
        self.assertEqual(out["native"]["calls"], 8704)
        self.assertEqual(out["left"]["calls"], 68)

    def test_wrong_order_missing_arm_late_or_premature_stop(self):
        for edit in (lambda b: b[0].reverse(), lambda b: b[0].pop(), lambda b: b[0].append(b[0][1]),
                     lambda b: b[1].append(b[0][1]), lambda b: b.pop(), lambda b: b.clear(),
                     lambda b: b[1][0]["ids"].pop(), lambda b: b[1][0]["ns"].__setitem__(0, 0),
                     lambda b: b[0][0]["ids"].__setitem__(1, True)):
            blocks, scores, ref = trials(dict(left=(0, 0), suffix3=(0, 67), suffix7=(1, 1), suffix1=(2, 4)))
            edit(blocks)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                f.summarize(blocks, scores, ref)
        blocks, scores, ref = trials({m: (0, 0) for m in MODES[1:]})
        self.assertEqual(len(blocks), 1)
        self.assertFalse(f.summarize(blocks, scores, ref)["exact"])
        blocks.append([blocks[0][0]])
        with self.assertRaisesRegex(ValueError, "late stop"):
            f.summarize(blocks, scores, ref)


if __name__ == "__main__":
    unittest.main()
