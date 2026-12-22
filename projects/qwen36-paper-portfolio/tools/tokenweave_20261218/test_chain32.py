"""Synthetic CPU controls. No throughput estimates or NPU measurements."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch

import chain32 as c
import test_mix27 as fixture
import test_tile28 as formats


class Plans(unittest.TestCase):
    def test_selection(self):
        src={"wo":2,"wq":29,"wup":2,"wd":2}
        s=c.spec(src,c.choices("g","gdqo"))
        self.assertEqual(s["packed"],["wup","wd","wo"])
        self.assertEqual(s["changes"],["wd","wo"])
        self.assertEqual(s["actual"]["C"],dict(src,wup=29))
        with self.assertRaisesRegex(RuntimeError,"no incremental"):
            c.spec(src,c.choices("gd","gdq"))
        for bad in (("x","g"),("gd","gd"),("g","c")):
            with self.assertRaises(RuntimeError):
                c.choices(*bad)
        with self.assertRaisesRegex(RuntimeError,"unsupported"):
            c.spec(dict(src,wo=3),c.choices("g","gdqo"))

    def test_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            info=c.runner.tw_inputs.shapes(7184,3)
            frames=[dict(step=17,rows=7184,layer=3,metadata=[])]
            for rank in range(4):
                file=root/c.held.capture.PLUGIN/f"rank-{rank}"/"17.json"
                file.parent.mkdir(parents=True)
                raw={k:dict(fmt=2,shape=info[k]) for k in c.KEYS.values()}
                raw["wo"]["fmt"]=29 if rank==2 else 2
                file.write_bytes(json.dumps(dict(step=17,rank=rank,physical=rank+2,layer=3,
                                                 tensors=raw)).encode())
                frames[0]["metadata"].append(sha256(file.read_bytes()).hexdigest())
            actual=c.metadata(root,frames,c.choices("g","gdqo"))
            self.assertEqual(actual["17"][2]["captured"]["wo"],29)
            self.assertEqual(actual["17"][1]["captured"]["wo"],2)
            file.write_bytes(b"{}")
            with self.assertRaisesRegex(RuntimeError,"drift"):
                c.metadata(root,frames,c.choices("g","gdqo"))


class Replay(unittest.TestCase):
    setUpClass=classmethod(fixture.Replay.setUpClass.__func__)

    def setUp(self):
        fixture.Replay.setUp(self)
        z,parent=formats.select("Z")
        for p in (patch.object(c,"z",z),patch.object(c,"parent",parent)):
            p.start()
            self.addCleanup(p.stop)
        self.fake=NS(npu_format_cast=formats.cast,get_npu_format=formats.fmt)
        self.shapes=dict(wo=[4,3],wup=[8,4],wd=[4,4],wq=[5,4])
        for p in (patch.dict(sys.modules,{"torch_npu":self.fake}),
                  patch.object(c.runner.tw_inputs,"shapes",return_value=self.shapes)):
            p.start()
            self.addCleanup(p.stop)
        self.policy=c.choices("g","gdqo")
        self.geom=c.held.SCREEN
        spec=c.spec(dict.fromkeys(c.KEYS.values(),2),self.policy)
        self.table={str(step):[spec]*4 for step,_,_ in self.geom}
        self.prev=parent.plan(None)[0]
        self.plan=c.configure(self.prev,self.geom,self.table,self.policy,None)

    def prep(self,n):
        args,cpu=fixture.Replay.prep(self,n)
        t,dist,d,stream,norm=args
        t.npu.config=NS(allow_internal_format=False)
        t.equal=torch.equal
        def linear(x,w):
            name=next(k for k in c.KEYS.values() if list(w.shape)==self.shapes[k])
            cpu.op(name,x,3)
            return torch.nn.functional.linear(x.float(),w.float()).bfloat16()
        t.nn.functional.linear=linear
        return args

    def test_binding_and_control(self):
        self.assertEqual(self.plan["pin"],c.identity({k:v for k,v in self.plan.items() if k!="pin"}))
        self.assertEqual(self.plan["policies"],dict(C="g",Z="gdqo"))
        info={}
        pre,_=c.kernels(self.plan,self.geom,17,0,info)
        args=self.prep(7184)
        row=pre(*args)
        self.assertTrue(row["complete"])
        self.assertEqual(row["full"],{"C":[],"Z":[]})
        self.assertEqual(info["formats"],self.table["17"][0])
        self.assertEqual(info["roundtrips"],4)
        self.assertEqual(row["calls"]["C"],row["calls"]["Z"])
        self.assertEqual(row["calls"]["Z"],c.m.schedule(self.plan["layouts"]["7184"]["Z"]))
        self.assertTrue(all(formats.fmt(args[2][k])==2 for k in c.KEYS.values()))

    def test_weight_drift(self):
        args=self.prep(7184)
        def bad(w,kind):
            y=formats.cast(w,kind)
            if kind==2:
                y.view(torch.int16)[0,1]^=1
            return y
        self.fake.npu_format_cast=bad
        pre,_=c.kernels(self.plan,self.geom,17,0,{})
        with self.assertRaisesRegex(RuntimeError,"weight drift"):
            pre(*args)

    def test_partial_preflight_never_times(self):
        s=c.session(self.plan,self.geom,self.geom,0)
        args=self.prep(7184)
        args[2]["act"].view(torch.int16)[0,0]^=1
        with patch.object(c.m.screen.base,"burst",side_effect=AssertionError):
            row=s.execute(*args)
        self.assertEqual(row["full"],{"C":["act"]})
        self.assertFalse(row.get("complete"))
        self.assertEqual(s.passed,0)
        self.assertEqual(list(s),self.geom)

    def test_full_chain_and_review(self):
        frames=[dict(step=s,rows=n,layer=l) for s,l,n in self.geom]
        session=c.session(self.plan,frames,self.geom,0)
        data=[]
        for frame in session:
            rec=session.execute(*self.prep(frame["rows"]))
            self.assertTrue(rec["complete"])
            data.append(dict(rec,**frame))
        self.assertEqual(len(data),8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            def read():
                for rank in range(4):
                    doc=dict(rank=rank,physical=rank+2,config=self.plan,frames=deepcopy(data))
                    for row in doc["frames"]:
                        row["chain32"].update(rank=rank,physical=rank+2)
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(c.runner.tw_inputs,"private"):
                    return c.review(out,self.plan)
            r=read()
            self.assertEqual(r["comparison"],"gdqo_vs_g")
            self.assertEqual(r["exact_chain_checks"],2272)
            self.assertEqual(len(r["active_layouts"]),32)
            self.assertFalse(r["holdout_complete"] or r["model_claim"])
            previous=data[4]["chain32"]["roundtrips"]
            data[4]["chain32"]["roundtrips"]=2
            with self.assertRaisesRegex(RuntimeError,"storage mismatch"):
                read()
            data[4]["chain32"]["roundtrips"]=previous
            data[-1]["samples"][3]["order"].reverse()
            with self.assertRaisesRegex(RuntimeError,"order"):
                read()
            data[-1]["samples"][3]["order"].reverse()
            data[1]["calls"]["Z"][0][1]+=1
            with self.assertRaisesRegex(RuntimeError,"preflight"):
                read()

    def test_holdout_requires_positive_screen(self):
        self.prev["plan_sha"]=c.xy.base.CAPTURE
        frames=[dict(step=s,layer=l,rows=n) for s,l,n in self.geom]
        with patch.object(c.parent,"plan",return_value=(self.prev,frames)), \
             patch.object(c,"metadata",return_value=self.table), \
             patch.object(c,"review",return_value={"eligible_for_holdout":{"Z":False}}), \
             patch.object(c.held,"prepare",side_effect=AssertionError):
            with self.assertRaisesRegex(RuntimeError,"screen did not clear"):
                c.prepare(Path("other_root/hold/candidate"),screen=Path("screen/results"))


if __name__=="__main__":
    unittest.main()
