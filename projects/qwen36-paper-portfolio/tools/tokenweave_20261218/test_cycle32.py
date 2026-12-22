"""CPU contract clocks for the observed C cycle, never device performance."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import cycle32 as m
import open28
import test_cross26 as fixture
from test_weave import CPU, Event, inputs


class Cycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Cross.setUpClass.__func__(cls)
        cls.obs = open28.f.render("a"*64)
        cls.body = m.render(cls.obs)
        ns = {}
        exec(cls.body,ns)
        cls.Frame = ns["_Frame29"]
        cls.row = cls.simulate()

    @classmethod
    def simulate(cls):
        n = 7184
        d = inputs(n)
        cpu = CPU(d)
        t = cpu.torch
        ids = cls.mod.indices(torch,"cpu",n,2304)
        frame = cls.Frame(t,8,[[0,7182],[32768,2]])
        layers = [NS(mlp=NS(gate_up_proj=NS(weight=d["wup"])))]*64
        frame.layer = 1
        calls = []
        def original(*a,**kw):
            calls.append(frame.layer)
            return cls.mod.compute(*a,**kw)
        project = frame.project(original,layers)
        def delay():
            cpu.main.clock+=1
            return "identity"
        def interval():
            delay()
            if frame.layer in (2,6):
                frame.timed(delay,"fia",2)()
            else:
                frame.timed(delay,"fla",(3,4,5))()
                frame.timed(delay,"vtc",(3,4,5))()
            return delay()
        attention = frame.timed(interval,"attention",2)
        for i in range(2,7):
            dummy = NS(shape=(3584 if i in (2,6) else 4096,4))
            state = dict(d,packed_out=True,packed_in=False,wq=dummy)
            t.nn.functional.linear = lambda x,w:cpu.linear(x,d["wq"] if w is dummy else w)
            project(t,state,cpu.ar,cpu.norm,ids,2304,cpu.comm)
            if i in (2,6):
                attention()
            else:
                frame.timed(delay,"ba",(3,4,5))()
                frame.timed(interval,"gdn",(3,4,5))()
        if calls!=[2,3,4,5,6]:
            raise AssertionError(calls)
        frame.layer = 62
        with patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True):
            return frame.receipt()

    def test_worker(self):
        self.assertTrue(self.body.startswith(self.obs))
        src = self.body[len(self.obs):]
        for op in (b".synchronize(",b".cpu(",b".item("):
            self.assertNotIn(op,src)
        self.assertIn(b'f.events["attention7.start"].query()',src)
        with self.assertRaisesRegex(RuntimeError,"source"):
            m.render(self.body)

    def test_accounting(self):
        e = self.row["ms"]
        s = m.summarize(e)
        self.assertEqual(s["whole"],sum(s[f"{i}/edge"] for i in range(2,6)))
        self.assertEqual(s["attention_cycle"],e["attention7.start"]-e["attention.start"])
        self.assertEqual(s["attention_cycle"],s["whole"]-s["attention_head"]+s["attention_tail"])
        self.assertEqual(s["fia"],1)
        self.assertEqual(s["attention"],3)
        for tag in ("fla","vtc","ba"):
            self.assertEqual(s[tag],3)
        self.assertEqual(s["gdn"],12)
        self.assertEqual(s["o"],36)
        self.assertEqual(s["mlp"],84)
        self.assertEqual(s["q"],36)
        self.assertEqual(s["ar_norm_sum"],72)
        self.assertTrue(0<s["compute_ar_norm_intersection"]<=s["ar_norm_sum"])

    def test_missing_and_reordered(self):
        e = self.row["ms"]
        for k in ("2/ar1.2.end","5/merge_q.end","5/q.2.end","4/wait.1.end",
                  "attention7.start","fia.start","4/ba.end","5/vtc.start","3/fla.start","done"):
            bad = dict(e)
            del bad[k]
            with self.assertRaisesRegex(RuntimeError,"missing"):
                m.summarize(bad)
        for k in ("3/gdn.end","3/wait.3.end","4/mlp.1.start","4/o.1.end","5/ar2.2.end"):
            with self.assertRaisesRegex(RuntimeError,"order"):
                m.summarize(dict(e,**{k:1e6}))
        with self.assertRaisesRegex(RuntimeError,"empty"):
            m.summarize(dict(e,**{"5/ba.end":e["5/ba.start"]}))
        with self.assertRaisesRegex(RuntimeError,"invalid time"):
            m.summarize(dict(e,done=float("nan")))

    def test_four_rank_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d)
            root = owner/"Bobs"
            path = root/"q38_overlap29"
            path.mkdir(parents=True)
            samples = root/"q38_observe"
            samples.mkdir()
            pins = {}
            ctx = NS(length=32768,rendered={"tw_observe.py":"observer","tw_lean.py":m.base._CORE29,
                                          "vtc22.py":"vtc"})
            for rank in range(4):
                head = dict(rank=rank,physical=rank+2,pid=rank+9,source="observer")
                raw = json.dumps(head).encode()
                key = f"sample-{rank}.jsonl"
                (samples/key).write_bytes(raw)
                pins[key] = sha256(raw).hexdigest()
                e = {k:v*(2 if rank==2 else 1) for k,v in self.row["ms"].items()}
                if rank==0:
                    e["attention7.start"]+=e["done"]*2
                frames = [dict(self.row,index=i,ms=e) for i in m._STEPS]
                rec = dict(head,core=m.base._CORE29,vtc="vtc",frames=frames)
                (path/f"rank-{rank}.json").write_text(json.dumps(rec))
            layout = [[["x",0,7182,0],["y",32768,2,1]] for _ in range(56)]
            layout.insert(0,[["z",0,36,0]])
            arm = dict(layout=layout,summary=dict(trace_sha256=pins,eligible_steps=56))
            rows = [dict(position=i+1) for i in range(512)]
            report = m.extract(ctx,owner,arm,rows)
            self.assertEqual([x["step"] for x in report["samples"]],[9,25,41,57])
            self.assertFalse(report["timing_gain_claim"])
            for sample in report["samples"]:
                self.assertEqual(sample["slow_rank"],2)
                self.assertEqual(sample["slow_physical"],4)
                self.assertEqual(sample["attention_slow_rank"],0)
                self.assertEqual(sample["attention_slow_ms"],max(sample["rank_attention_cycle_ms"]))
                spans = sample["slow_rank_ms"]
                self.assertEqual(spans["whole"],sum(spans[k] for k in report["partition"]))
                self.assertEqual(spans["ba"],6)
            layout[8].reverse()
            with self.assertRaisesRegex(RuntimeError,"layout"):
                m.extract(ctx,owner,arm,rows)
            layout[8].reverse()
            del rec["frames"][3]["ms"]["5/ba.start"]
            (path/"rank-3.json").write_text(json.dumps(rec))
            with self.assertRaisesRegex(RuntimeError,"missing"):
                m.extract(ctx,owner,arm,rows)
            (path/"rank-3.json").unlink()
            with self.assertRaisesRegex(RuntimeError,"inventory"):
                m.extract(ctx,owner,arm,rows)


if __name__=="__main__":
    unittest.main()
