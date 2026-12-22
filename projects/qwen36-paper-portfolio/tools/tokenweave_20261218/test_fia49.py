"""Offline TND, timing, signed-zero and audit controls. No NPU required."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t
import fia49 as f


class Clock:
    def __init__(self):
        self.counter = 0
        self.done = False

    def current_stream(self):
        return self

    def synchronize(self):
        assert not self.done
        self.done = True

    def Event(self, enable_timing):
        assert enable_timing
        event = SimpleNamespace()
        def record():
            assert not self.done
            self.counter += 1
            event.idx = self.counter
        def elapsed(end):
            assert self.done
            return float(end.idx-event.idx)
        event.record, event.elapsed_time = record, elapsed
        return event


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = t.get_num_threads()
        t.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        t.set_num_threads(cls.threads)

    def test_schedule(self):
        f.verify()
        self.assertEqual(f.N_BLOCKS * f.REPS, 512)
        traces = set()
        for i in range(f.N_BLOCKS):
            order = f.schedule(i)
            traces.add(tuple(order))
            self.assertEqual(order, f.schedule(i))
            self.assertEqual(sum(order[:f.WARM]), f.WARM//2)
            self.assertEqual(sum(order[f.WARM:]), f.REPS//2)
        self.assertEqual(len(traces), f.N_BLOCKS)

    def sample(self, mutate=None):
        live = t.zeros(f.SHAPE, dtype=t.bfloat16)
        body = dict(f.base.KW, query=live.clone(), key=live.clone(), value=live.clone())
        scores, lses, blocks = [], [], []
        for b in range(f.N_BLOCKS):
            trace = []
            clock = Clock()
            def op(**kw):
                self.assertFalse(clock.done)
                arm = int("softmax_lse_flag" in kw)
                if arm:
                    self.assertIs(kw.pop("softmax_lse_flag"), True)
                self.assertEqual(set(kw), set(body))
                self.assertTrue(all(kw[k] is x for k,x in body.items()))
                y = live.clone()
                z = t.ones(25,6,1) if arm else None
                pair = len(trace)//2
                trace.append(arm)
                if mutate:
                    return mutate(b, pair, arm, y, z, body)
                return y, z
            with patch.object(t, "npu", clock, create=True):
                blocks.append(f.block_record(t, op, body, live, b, scores, lses))
            self.assertEqual(trace, [x for a in f.schedule(b) for x in (a,1-a)])
            self.assertEqual(clock.counter, 4*(f.WARM+f.REPS))
            self.assertTrue(clock.done)
        ref = f.digest(live.view(t.int16))
        summary = f.summarize(blocks, scores, lses, ref)
        data = dict(rank=1, physical=3, logical=0, manifest=f.CAPTURE[1], owner=f.OWNER, role="Aobs",
                    layer=3, step=824, kv_rows=2*sum(f.base.LENGTHS), reference=ref, blocks=blocks,
                    scores=scores, lses=lses, source=f.source(), sources=f.PINS, plan=f.PLAN,
                    args=f.base.KW, args_sha256=f.args_digest(), torch="cpu", torch_npu="mock",
                    summary=summary)
        return json.loads(json.dumps(data, allow_nan=False))

    def test_full_size(self):
        res = f.audit(self.sample())
        self.assertTrue(res["exact"])
        self.assertFalse(res["formal"] or res["numerical_approval"] or res["fix_proven"])
        self.assertEqual(res["calls"], 1088)
        self.assertEqual(res["measured"]["aux"]["calls"], 512)
        self.assertEqual(res["timing"]["device"]["paired_extra_us"], 0)
        self.assertGreater(res["timing"]["host_submit"]["native_us"], 0)
        self.assertEqual(res["order_costs"]["lse_first"]["pairs"], 256)
        self.assertEqual(res["order_costs"]["native_first"]["pairs"], 256)

    @patch.multiple(f, N_BLOCKS=2, WARM=2, REPS=4)
    def test_disagree_or_repeat_wrong(self):
        def drift(b,i,arm,y,z,body):
            if arm or (b,i)==(0,0):
                y[22,4,0] = -0.0
            return y,z
        res = f.audit(self.sample(drift))
        self.assertFalse(res["exact"])
        self.assertEqual(res["all_calls"]["native"]["different_from_capture"], 1)
        self.assertEqual(res["all_calls"]["native"]["different_from_first"], 11)
        self.assertEqual(res["all_calls"]["native"]["consecutive_changes"], 1)
        self.assertEqual(res["measured"]["native"]["different_from_capture"], 0)
        self.assertEqual(res["measured"]["lse"]["different_from_capture"], 8)
        self.assertEqual(res["measured"]["lse"]["changed_slot11"], 8)
        self.assertEqual(res["measured"]["lse"]["unique"], 1)
        self.assertEqual(res["measured"]["different_pairs"], 8)

    @patch.multiple(f, N_BLOCKS=1, WARM=2, REPS=4)
    def test_nonfinite_keeps_both_arms(self):
        def bad(b,i,arm,y,z,body):
            if arm and i==2:
                z[0,0] = float("nan")
            if not arm and i==3:
                y[0,0,2] = float("inf")
            return y,z
        res = f.audit(self.sample(bad))
        self.assertFalse(res["exact"])
        self.assertEqual(res["measured"]["aux"]["nonfinite_calls"], 1)
        self.assertEqual(res["measured"]["native"]["nonfinite_words"], 1)
        self.assertEqual(res["measured"]["lse"]["nonfinite_words"], 0)
        self.assertEqual(res["measured"]["aux"]["unique"], 2)

    @patch.multiple(f, N_BLOCKS=1, WARM=2, REPS=4)
    def test_lse_stability_and_placeholder(self):
        def lse(b,i,arm,y,z,body):
            if arm and i==4:
                z[2,1] += 1
            return y,z
        res = f.audit(self.sample(lse))
        self.assertFalse(res["exact"])
        self.assertEqual(res["measured"]["aux"]["different_from_first"], 1)
        self.assertEqual(res["measured"]["different_pairs"], 0)
        res = f.audit(self.sample(lambda b,i,arm,y,z,body: (y,None)))
        self.assertFalse(res["exact"])
        self.assertEqual(res["all_calls"]["missing_aux"], 6)
        self.assertEqual(res["measured"]["lse"]["calls"], 4)

    @patch.multiple(f, N_BLOCKS=1, WARM=2, REPS=4)
    def test_alias_or_rewrite(self):
        with self.assertRaisesRegex(ValueError, "alias"):
            self.sample(lambda b,i,arm,y,z,body: (body["query"],z))
        data = self.sample()
        for k,v in (("summary",{}),("rank",0),("logical",1),("physical",5),("step",822),
                    ("source",""),("manifest",f.CAPTURE[3]),("args",{}),("plan",{}),
                    ("reference","0"*64),("blocks",[]),("kv_rows",0)):
            with self.assertRaises(ValueError):
                f.audit(dict(data, **{k:v}))
        for index in range(len(f.COLUMNS)):
            altered = deepcopy(data)
            row = altered["blocks"][0]["trials"][0]
            row[index] = (1-row[0]) if index==0 else -1
            with self.assertRaises(ValueError):
                f.audit(altered)
        data["scores"][0]["rows"][5] = 2
        with self.assertRaises(ValueError):
            f.audit(data)


if __name__ == "__main__":
    unittest.main()
