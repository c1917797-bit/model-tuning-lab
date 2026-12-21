"""Synthetic CPU controls only. Never load a model or select a device."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import place27 as p

try:
    import torch
except ImportError:
    torch=None


def case():
    def block(start,q,d,m):
        return dict(start=start,q=q,offset=d,total=m)
    chunks={"A":[block(2,4,0,6),block(6,4,2,7)],
            "C":[block(2,2,1,7),block(4,6,0,6)]}
    return dict(chunks=chunks,rows=p.splits(chunks,2,10),length=10,key="synthetic",cached=2)


class Geometry(unittest.TestCase):
    def test_intersections(self):
        rows=case()["rows"]
        self.assertEqual([(x["start"],x["end"]) for x in rows],[(2,4),(4,6),(6,10)])
        self.assertEqual([x["loc"]["A"]["offset"] for x in rows],[0,2,2])
        self.assertEqual([x["loc"]["C"]["offset"] for x in rows],[1,0,2])
        self.assertEqual([x["shorter"] for x in rows],["A","A","C"])
        for row in rows:
            loc=row["loc"]
            self.assertEqual(row["bridge"],dict(offset=loc[row["shorter"]]["offset"],
                                                 total=max(v["total"] for v in loc.values())))

    def test_gaps_and_apc(self):
        for field,value in (("start",0),("q",5),("total",8065),("offset",-1)):
            chunks=case()["chunks"]
            chunks["A"][0][field]=value
            with self.assertRaises(ValueError):
                p.splits(chunks,2,10)
        with self.assertRaises(ValueError):
            p.splits(case()["chunks"],0,10)

    def test_source_pins(self):
        self.assertIn("geom64_27.py",p.sources(True))
        self.assertNotIn("geom64_27.py",p.sources(False))

    def test_freeze_inputs(self):
        with TemporaryDirectory() as d:
            a,c=Path(d)/"control",Path(d)/"candidate"
            for length,(key,cached) in p.LENGTHS.items():
                paths=[]
                for root,role in ((a,"Aobs"),(c,"Bobs")):
                    f=root/role/"client"/key/"request.json"
                    f.parent.mkdir(parents=True)
                    f.write_text(json.dumps(dict(prompt=list(range(length)))),encoding="ascii")
                    paths.append(f)
                blocks=[dict(start=i,q=min(length-i,7168),begin_row=5,offset=5,total=7173,
                             step=j,slot=1) for j,i in enumerate(range(cached,length,7168),1)]
                arms={k:dict(cached=cached,blocks=blocks,chunks=blocks) for k in p.SIDES}
                doc=dict(length=length,target=key,request=key,arms=arms,**arms)
                x=p.freeze(doc,a,c)
                self.assertEqual(x["rows"][0]["start"],cached)
                self.assertEqual(x["rows"][-1]["end"],length)
                self.assertNotIn("prompt",json.dumps(x))
                paths[1].write_text("{}",encoding="ascii")
                with self.assertRaises(ValueError):
                    p.inputs(x)


class Toy:
    """CPU stand-in sensitive to both offset and height, with no row interaction."""
    def __init__(self):
        self.weights={"ba":object()}
        self.calls=[]
    def gemm(self,x,w,b):
        y=x[:,:24].clone()
        y[:,1]=torch.arange(len(x),dtype=torch.bfloat16)
        y[:,2]=float(len(x))
        return y
    def project(self,ids,offset,total):
        self.calls.append((len(ids),offset,total))
        x=torch.zeros((total,5120),dtype=torch.bfloat16)
        local=slice(offset,offset+len(ids))
        x[local]=torch.tensor(ids,dtype=x.dtype)[:,None]
        return dict(norm_in=x[local],qkv=x[local,:2560],z=x[local,:1536],
                    ba=self.gemm(x,self.weights["ba"],None)[local])


@unittest.skipIf(torch is None,"CPU torch absent")
class Projection(unittest.TestCase):
    def setUp(self):
        self.case=case()
        self.m=Toy()
        cache={}
        self.events=[p.probe(torch,self.m,self.case,list(range(10)),r,cache) for r in self.case["rows"]]

    def test_factors_and_reuse(self):
        self.assertEqual(self.m.calls,[(4,0,6),(2,1,7),(6,0,6),(4,2,7)])
        for row,evt in zip(self.case["rows"],self.events):
            self.assertTrue(p.validate(evt,row))
        result=p.summarize(self.events)
        self.assertEqual(result["offset_only"],dict(values=4,rows=4,first=[2,1]))
        self.assertEqual(result["height_only"],dict(values=6,rows=6,first=[2,2]))
        self.assertEqual(result["ba"],dict(values=10,rows=8,first=[2,1]))
        self.assertEqual(result["fixed_ba"],result["ba"])
        self.assertEqual(result["z"]["values"],0)

    def test_word_guards(self):
        x=torch.tensor([[0.,-0.]],dtype=torch.bfloat16)
        y=p.bits(torch,x,1,2)
        self.assertEqual(p.difference(y,y[:,::-1],16128),dict(values=2,rows=1,first=[16128,0]))
        x[0,0]=float("nan")
        with self.assertRaises(ValueError):
            p.bits(torch,x,1,2)

    def test_drift(self):
        original=self.events[0]
        for field in ("count","position","hash","geometry"):
            x=deepcopy(original)
            if field=="count":
                x["delta"]["ba"]["values"]=0
            elif field=="position":
                x["delta"]["ba"]["first"]=[4,0]
            elif field=="hash":
                x["hashes"]["C.ba"]=x["hashes"]["A.ba"]
            else:
                x["row"]["end"]+=1
            with self.assertRaises(ValueError):
                p.validate(x,original["row"])
        x=deepcopy(original)
        x["hashes"]["bridge2"]="0"*64
        x["delta"]["repeat_bridge"]=dict(values=1,rows=1,first=[2,0])
        self.assertFalse(p.validate(x,original["row"]))

    def test_receipt_inventory_and_aggregate(self):
        import strict24
        with TemporaryDirectory() as d:
            wd=Path(d)
            root=wd/"owner"
            out=root/"results"
            out.mkdir(parents=True)
            (root/"exit_code").write_text("0")
            def line(f):
                return sha256(f.read_bytes()).hexdigest()+"  ./"+f.relative_to(root).as_posix()+"\n"
            (root/"SHA256SUMS").write_text(line(root/"exit_code"),encoding="ascii")
            weights={"norm":"x","ba":"y","qkvz":"z"}
            for i in range(4):
                model=dict(index=p.emb.INDEX,rank=i,tp=4,formats=dict(norm=2,qkvz=2,ba=2),
                           weight_sha256=weights,eps=1e-6,norm="torch.ops._C_ascend.npu_gemma_rms_norm",
                           gemm="torch.nn.functional.linear",order=["q","k","v","z","b","a"])
                head=dict(pin="trial",rank=i,physical=i+2,worker=101+i,model=model,torch="cpu",torch_npu="toy")
                (out/f"rank-{i}.jsonl").write_text("\n".join(map(json.dumps,
                    [head]+[dict(v,length=10) for v in self.events])),encoding="ascii")
            manifest=wd/"owner.evidence"
            manifest.write_text("".join(line(f) for f in root.rglob("*") if f.is_file()),encoding="ascii")
            opt=NS(plan=None,pin="trial",out=out,receipt=p.tw_capture.sha(manifest))
            cfg=dict(cases=[self.case],weights=[weights]*4)
            with patch.object(p,"HERE",wd),patch.object(p,"load_plan",return_value=cfg),\
                 patch.object(p.emb,"_ranges",return_value=None),\
                 patch.object(strict24,"weight_hashes",return_value=weights):
                report=p.audit(opt)
                summary=report["summary"]["synthetic"]
                self.assertEqual(summary["words_different"]["ba"],40)
                self.assertTrue(summary["height_sensitive"] and summary["offset_sensitive"])
                self.assertEqual(summary["first_ba_position_rank_column"],[2,0,1])
                self.assertFalse(report["causal_attribution"] or report["numerical_gate_passed"])
                (out/"rank-3.jsonl").write_text("drift")
                with self.assertRaises(ValueError):
                    p.audit(opt)


if __name__=="__main__":
    unittest.main()
