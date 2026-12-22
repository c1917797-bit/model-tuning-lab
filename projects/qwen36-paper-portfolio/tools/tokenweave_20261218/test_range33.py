"""Synthetic CPU controls; no real NPU format or timing claim."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch

import range33 as m


class Screens(unittest.TestCase):
    def setUp(self):
        self.shapes=dict(wo=[5,3],wup=[8,5],wd=[5,4],wq=[6,5],
                         x=[7,3],norm1=[7,5],norm2=[7,5])
        self.t=NS(bfloat16=torch.bfloat16,int16=torch.int16,nn=torch.nn,
                  ops=NS(npu=NS(npu_swiglu=self.swi)),npu=NS(synchronize=lambda:None))
        self.formats={}
        self.npu=NS(get_npu_format=lambda x:self.formats.get(x.data_ptr(),2),
                    npu_format_cast=self.cast)
        g=torch.Generator().manual_seed(33)
        self.d={k:torch.randn(s,dtype=torch.bfloat16,generator=g) for k,s in self.shapes.items()}
        self.d["act"]=torch.zeros(7,4,dtype=torch.bfloat16)
        x=m.chain(self.t,self.d,7,self.d)
        self.d.update(o=x[0],up=x[1],act=x[2],down=x[3],q=x[5])
        self.frame=dict(step=17,layer=3,rows=7)

    def swi(self,x):
        a,b=x.float().chunk(2,dim=-1)
        return (torch.nn.functional.silu(a)*b).bfloat16()

    def cast(self,x,fmt):
        y=x.clone()
        self.formats[y.data_ptr()]=fmt
        return y

    def test_signed_zero_and_nan(self):
        a=torch.zeros(3,dtype=torch.bfloat16)
        b=a.clone()
        b[1]=-0.
        self.assertEqual(m.compare(torch,a,b),[1,1])
        b[0]=float("nan")
        with self.assertRaisesRegex(RuntimeError,"nonfinite"):
            m.compare(torch,a,b)

    def test_both_original_formats_and_parameter(self):
        self.formats[self.d["wq"].data_ptr()]=29
        formats=dict(wo=2,wup=2,wd=2,wq=29)
        with patch.object(m.ti,"shapes",return_value=self.shapes),patch.object(m,"HEIGHTS",(1,2,4)):
            out=m.screen(self.t,self.npu,self.d,self.frame,formats)
        self.assertEqual(out["rows"],[[h]+[[0,-1]]*6 for h in (1,2,4,7)])
        for k in ("captured_full","nd_full","nz_full","switched"):
            self.assertEqual(out[k],[[0,-1]]*6)

    def test_down_isolated_from_up(self):
        a=m.chain(self.t,self.d,5,self.d)
        w=dict(self.d,wup=torch.zeros_like(self.d["wup"]))
        b=m.chain(self.t,self.d,5,w)
        self.assertEqual([k for k,x,y in zip(m.FIELDS,a,b) if not torch.equal(x,y)],["up","act","down"])
        c=m.chain(self.t,self.d,5,dict(self.d,wd=torch.zeros_like(self.d["wd"])))
        self.assertEqual([k for k,x,y in zip(m.FIELDS,a,c) if not torch.equal(x,y)],["down","down_fixed_input"])

    def test_reject_silent_cast(self):
        self.npu.npu_format_cast=lambda x,fmt:x
        with self.assertRaisesRegex(RuntimeError,"roundtrip"):
            m.pack(self.t,self.npu,self.d,self.shapes,dict.fromkeys(m.WEIGHTS,2))


class Receipts(unittest.TestCase):
    def setUp(self):
        self.frames=[]
        self.formats={}
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        for i,(step,layer) in enumerate(m.ti.LAYERS.items()):
            frame=dict(step=step,layer=layer,metadata=[],rows=[7184,7200,7722,7218][i])
            self.frames.append(frame)
            self.formats[str(step)]=[]
            for r in range(4):
                fmt=dict(wo=2,wup=2,wd=2,wq=29 if r==2 else 2)
                self.formats[str(step)].append(fmt)
                file=self.root/m.ti.PLUGIN/f"rank-{r}"/f"{step}.json"
                file.parent.mkdir(parents=True,exist_ok=True)
                payload=json.dumps(dict(step=step,layer=layer,rank=r,physical=r+2,
                                        tensors={k:dict(fmt=v) for k,v in fmt.items()})).encode()
                file.write_bytes(payload)
                frame["metadata"].append(sha256(payload).hexdigest())
        mock=patch.object(m.ti,"plan",return_value=dict(frames=self.frames))
        mock.start()
        self.addCleanup(mock.stop)
        self.cfg=m.plan(self.root)
        def result(f,r):
            clean=lambda:[[0,-1] for _ in m.FIELDS]
            return dict(step=f["step"],layer=f["layer"],formats=self.formats[str(f["step"])][r],
                        roundtrips=4,parameter_replacements=4,
                        rows=[[h]+clean() for h in list(m.HEIGHTS)+[f["rows"]]],
                        captured_full=clean(),nd_full=clean(),nz_full=clean(),switched=clean())
        self.docs=[dict(rank=r,physical=r+2,versions=["cpu","mock"],config=self.cfg,
                        frames=[result(f,r) for f in self.frames]) for r in range(4)]

    def test_matrix(self):
        self.assertEqual(self.cfg["captured"],self.formats)
        self.assertEqual(len(set(m.HEIGHTS)),80)
        out=m.inspect(self.cfg,self.docs)
        self.assertTrue(out["all_exact"])
        self.assertEqual(out["checks"],7776)
        self.assertEqual(sum(out["totals"].values()),8160)
        self.assertEqual(self.cfg["heights"][:64],list(range(1,65)))
        self.assertEqual({m.ti.shapes(1,f["layer"])["q"][1] for f in self.frames},{3584,4096})

    def test_first_difference_and_limits(self):
        row=self.docs[3]["frames"][1]["rows"][0]
        row[6]=[1,3583]
        out=m.inspect(self.cfg,self.docs)
        self.assertFalse(out["all_exact"])
        self.assertEqual(out["failures"],[[35,3,1,"q",1,3583,"nd_vs_nz"]])
        row[6]=[1,3584]
        with self.assertRaisesRegex(RuntimeError,"count"):
            m.inspect(self.cfg,self.docs)

    def test_binding_and_switch(self):
        for mode in ("binding","coverage","parameter"):
            docs=copy.deepcopy(self.docs)
            if mode=="binding":
                docs[2]["physical"]=5
            elif mode=="coverage":
                docs[1]["frames"][1]["rows"].pop()
            else:
                docs[0]["frames"][0]["switched"][4]=[1,0]
            with self.assertRaisesRegex(RuntimeError,mode):
                m.inspect(self.cfg,docs)
        (self.root/m.ti.PLUGIN/"rank-2"/"48.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError,"layout manifest"):
            m.plan(self.root)


if __name__=="__main__":
    unittest.main()
