"""CPU protocol checks for rs34. Fake replication does not test HCCL."""
from copy import deepcopy
from unittest.mock import patch
import unittest

import rs34 as r


def zero(k):
    return dict(words=0,first=-1,zones=[0]*k)


def fake_piece(index,rows,rank):
    obj = dict(index=index,rows=rows,ar="a"*64,ar_vs_capture=zero(12 if index<2 else 1))
    if index<2:
        obj.update(rs=str(rank)*64,shards=[str(i)*64 for i in range(4)],
                   ag="a"*64,rs_vs_ar=zero(3),ag_vs_ar=zero(12),ag_vs_capture=zero(12))
    return obj


class Controls(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(pin="abcdef",env={"HCCL_DETERMINISTIC":"true"})
        self.source = {}
        self.docs = []
        for rank in range(4):
            doc = dict(rank=rank,physical=rank+2,pid=rank+100,torch="cpu",torch_npu=r.NPU,
                       pin=self.cfg["pin"],env=dict(self.cfg["env"]),backend="hccl",frames=[])
            self.docs.append(doc)
            for s,_,n in r.GEOM:
                f = dict(step=s,edges={})
                doc["frames"].append(f)
                p = r.parts(n)
                for src,dst in r.EDGES:
                    a = self.source[s,rank,src] = str(rank)*64
                    b = self.source[s,rank,dst] = "c"*64
                    f["edges"][src] = dict(input=a,capture=b,full=b,full_vs_capture=zero(1),
                                            pieces=[fake_piece(i,len(x),rank) for i,x in enumerate(p)])

    def test_receipt(self):
        out = r.inspect(self.cfg,self.docs,self.source)
        self.assertTrue(out["all_exact"])
        self.assertFalse(out["performance"])
        self.assertEqual(out["checks"],128)
        self.assertEqual(out["totals"]["ag_vs_ar"]["checks"],16)
        self.assertEqual(out["totals"]["ag_vs_ar"]["examined"],4*(2304*3+2688)*5120)
        self.assertEqual(out["totals"]["rs_vs_ar"]["examined"],out["totals"]["ag_vs_ar"]["examined"])

    def test_reject_one_changed_word(self):
        block = 192*r.WIDTH
        for rank,v in enumerate(self.docs):
            piece = v["frames"][0]["edges"]["o"]["pieces"][1]
            piece["ag"]="e"*64
            for key in ("ag_vs_ar","ag_vs_capture"):
                piece[key]=dict(words=1,first=7*block+2,zones=[0]*7+[1]+[0]*4)
            if rank==2:
                piece["rs_vs_ar"]=dict(words=1,first=block+2,zones=[0,1,0])
        out=r.inspect(self.cfg,self.docs,self.source)
        self.assertTrue(out["controls_exact"])
        self.assertFalse(out["all_exact"])
        self.assertEqual(out["totals"]["ag_vs_ar"]["words"],1)
        self.assertEqual(out["totals"]["rs_vs_ar"]["words"],1)
        self.assertEqual(len(out["failures"]),3)
        for v in self.docs:
            for field in ("ag_vs_ar","ag_vs_capture"):
                v["frames"][0]["edges"]["o"]["pieces"][1][field]["first"]=0
        with self.assertRaisesRegex(RuntimeError,"offset"):
            r.inspect(self.cfg,self.docs,self.source)

    def test_control_failure(self):
        for v in self.docs:
            edge = v["frames"][1]["edges"]["down"]
            edge["full"]="d"*64
            edge["full_vs_capture"]=dict(words=1,first=11,zones=[1])
        out=r.inspect(self.cfg,self.docs,self.source)
        self.assertFalse(out["controls_exact"])
        self.assertFalse(out["eligible_for_norm_probe"])

    def test_worker_mismatch(self):
        for field in ("physical","pid","pin","env"):
            d=deepcopy(self.docs)
            d[0][field]=None if field!="pid" else d[1]["pid"]
            with self.assertRaises(RuntimeError):
                r.inspect(self.cfg,d,self.source)

    def test_source_and_ag(self):
        for key in ("input","rs","ar","ag"):
            d=deepcopy(self.docs)
            edge = d[2]["frames"][2]["edges"]["down"]
            (edge if key=="input" else edge["pieces"][0])[key]="f"*64
            with self.assertRaises(RuntimeError):
                r.inspect(self.cfg,d,self.source)

    def test_geometry(self):
        for _,_,n in r.GEOM:
            a,b,c = r.parts(n)
            self.assertEqual(len(a),len(b))
            self.assertEqual(len(a),2688 if n==7722 else 2304)
            self.assertEqual(sorted(a+b+c),list(range(n)))
            self.assertEqual(sorted(c),c)
        with self.assertRaises(RuntimeError):
            r.parts(7342)

    def test_tiny_fixed_edge(self):
        import torch as t
        class Replica:
            def __init__(self):
                self.calls=[]
            def all_reduce(self,a):
                self.calls.append("AR")
                a.mul_(4)
            def reduce_scatter_tensor(self,b,a):
                self.calls.append("RS")
                self.pieces=(4*a).chunk(4)
                b.copy_(self.pieces[2])
            def all_gather_into_tensor(self,c,b):
                self.calls.append("AG")
                c.copy_(t.cat(self.pieces))
        layout=[list(range(0,24,2)),list(range(1,24,2)),[24,25]]
        src=t.arange(52).reshape(26,2).bfloat16()
        dist=Replica()
        with patch.object(r,"WIDTH",2):
            out=r.edge(t,dist,src,src*4,2,layout)
        self.assertEqual(dist.calls,["AR","AR","RS","AG","AR","RS","AG","AR"])
        self.assertEqual(out["pieces"][1]["ag_vs_capture"],zero(12))
        self.assertEqual(out["pieces"][0]["rs_vs_ar"],zero(3))


if __name__=="__main__":
    unittest.main()
