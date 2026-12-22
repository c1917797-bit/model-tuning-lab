"""Synthetic device clocks. No service is launched and no speed is inferred."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import open28
import overlap29 as m
import test_cross26 as fixture
from test_weave import CPU, Event, inputs


class Observation(unittest.TestCase):
    setUpClass = classmethod(fixture.Cross.setUpClass.__func__)

    def test_worker_render(self):
        for fn in (open28.render,open28.f.render):
            obs = fn("a"*64)
            rendered = m.render(obs)
            self.assertTrue(rendered.startswith(obs))
            ns = {}
            exec(rendered,ns)
            self.assertEqual(ns["_STEPS29"],m._STEPS29)
            self.assertNotIn(b".synchronize(",rendered[len(obs):])
            self.assertNotIn(b".cpu(",rendered[len(obs):])
            with self.assertRaisesRegex(RuntimeError,"source"):
                m.render(rendered)

    def simulate(self):
        n = 7184
        d = inputs(n)
        cpu = CPU(d)
        t = cpu.torch
        ids = self.mod.indices(torch,"cpu",n,2304)
        frame = m._Frame29(t,8,[[0,7182],[32768,2]])
        layers = [NS(mlp=NS(gate_up_proj=NS(weight=d["wup"])))]*64
        frame.layer = 1
        project = frame.project(self.mod.compute,layers)
        for i,width in ((2,3584),(3,4096)):
            # Use fixture arithmetic and the production C layout, advertising
            # the full model's two Q widths to the layer dispatch check.
            dummy = NS(shape=(width,4))
            state = dict(d,packed_out=True,packed_in=False,wq=dummy)
            t.nn.functional.linear = lambda x,w:cpu.linear(x,d["wq"] if w is dummy else w)
            out = project(t,state,cpu.ar,cpu.norm,ids,2304,cpu.comm)
            self.assertTrue(out["q"].is_contiguous())
            self.assertTrue(out["norm2"].is_contiguous())
            def delay():
                cpu.main.clock+=1
                return "identity"
            def interval():
                delay()
                frame.timed(delay,"fia" if i==2 else "fla",i)()
                if i==3:
                    frame.timed(delay,"vtc",i)()
                return delay()
            if i==3:
                frame.timed(delay,"ba",3)()
            self.assertEqual(frame.timed(interval,"attention" if i==2 else "gdn",i)(),"identity")
        frame.mark("done")
        frame.layer = 62
        with patch.object(Event,"elapsed_time",lambda self,other:other.time-self.time,create=True):
            return frame.receipt()

    def test_event_dependencies(self):
        row = self.simulate()
        spans = m.summarize(row["ms"])
        self.assertEqual(spans["whole"],spans["2/edge"]+spans["3/edge"])
        self.assertEqual(spans["fia"],1)
        self.assertEqual(spans["fla"],1)
        self.assertEqual(spans["2/gate"],3)
        self.assertEqual(spans["3/gate"],3)
        self.assertEqual(spans["ba"],1)
        for key in ("2/ar1.2.end","3/wait.1.end","done"):
            with self.assertRaisesRegex(RuntimeError,"order"):
                m.summarize(dict(row["ms"],**{key:1e6 if key!="done" else 1}))
        with self.assertRaisesRegex(RuntimeError,"invalid time"):
            m.summarize(dict(row["ms"],done=float("nan")))

    def test_grounded_geometry_and_four_ranks(self):
        event = self.simulate()
        frames = [dict(copy.deepcopy(event),index=i) for i in m._STEPS29]
        with tempfile.TemporaryDirectory() as d:
            owner = Path(d)
            root = owner/"Bobs"
            path = root/"q38_overlap29"
            path.mkdir(parents=True)
            samples = root/"q38_observe"
            samples.mkdir()
            pins = {}
            ctx = NS(length=32768,rendered={"tw_observe.py":"observer","tw_lean.py":m._CORE29,
                                          "vtc22.py":"vtc"})
            for rank in range(4):
                head = dict(rank=rank,physical=rank+2,pid=rank+9,source="observer")
                raw = json.dumps(head).encode()
                key = f"sample-{rank}.jsonl"
                (samples/key).write_bytes(raw)
                pins[key] = m._sha29(raw).hexdigest()
                rec = dict(head,core=m._CORE29,vtc="vtc",frames=frames)
                (path/f"rank-{rank}.json").write_text(json.dumps(rec))
            layout = [[["x",0,7182,0],["y",32768,2,1]] for _ in range(56)]
            layout.insert(0,[["z",0,36,0]])
            arm = dict(layout=layout,summary=dict(trace_sha256=pins,eligible_steps=56))
            rows = [dict(position=i+1) for i in range(512)]
            report = m.extract(ctx,owner,arm,rows)
            self.assertEqual([x["step"] for x in report["samples"]],[9,25,41,57])
            self.assertFalse(report["timing_gain_claim"])
            self.assertEqual(report["samples"][0]["observed"]["vtc"],4)
            arm["layout"][9-1].reverse()
            with self.assertRaisesRegex(RuntimeError,"layout"):
                m.extract(ctx,owner,arm,rows)
            arm["layout"][9-1].reverse()
            (path/"rank-3.json").unlink()
            with self.assertRaisesRegex(RuntimeError,"inventory"):
                m.extract(ctx,owner,arm,rows)


if __name__=="__main__":
    unittest.main()
