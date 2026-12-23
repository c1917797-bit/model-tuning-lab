"""CPU contract tests for S122 head grouping and its frozen audit."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import fla122 as f


def initial():
    return {a:[[0,0] for _ in range(4)] for a in f.ARMS}


def blocks(n):
    times={"A":217,"H":187,"S":232,"P":100}
    return [[dict(arm=a,peak=32,device=times[a],wall=times[a]+10,
                  same=[[True,True] for _ in range(4)]) for a in f.ORDER[i%4]] for i in range(n)]


class HeadContract(unittest.TestCase):
    def test_strides(self):
        meta={"cu":[0,3584,7168]}
        for k,h in zip(("q","k","v"),(4,4,12)):
            meta[k]=dict(shape=[1,7168,h,128],stride=[7168*h*128,128,7168*128,1],
                         dtype="torch.bfloat16")
        for k,d in (("g","float32"),("beta","bfloat16")):
            meta[k]=dict(shape=[1,7168,12],dtype="torch."+d)
        meta["initial_state"]=dict(shape=[2,12,128,128],dtype="torch.float32")
        f.specs(meta)
        meta["q"]["stride"][1]=512
        with self.assertRaises(ValueError):
            f.specs(meta)

    def test_slices_output_and_state(self):
        def tensor(*shape):
            return torch.arange(torch.Size(shape).numel(),dtype=torch.float32).reshape(*shape)
        q=tensor(1,4,8,4).transpose(1,2).bfloat16()
        k=-q
        v=tensor(1,12,8,4).transpose(1,2).bfloat16()
        g=tensor(1,8,12)
        beta=-g.bfloat16()
        h=tensor(2,12,4,4)
        preb=SimpleNamespace(cu_seqlens_host=[0,4,8],chunk_indices_chunk64_host=[0,0,1,0])
        main=SimpleNamespace(wait_stream=lambda x:events.append("join"))
        side=SimpleNamespace(wait_stream=lambda x:events.append("wait"))
        t=SimpleNamespace(cat=torch.cat,npu=SimpleNamespace(current_stream=lambda:main,
                                                           stream=lambda s:nullcontext()))
        def op(qa,ka,va,ga,ba,**kw):
            i=int(qa[0,0,0,0].item())//32
            j=i+qa.shape[1]
            events.append((i,j))
            a=slice(3*i,3*j)
            for x,y in ((qa,q.transpose(1,2)[:,i:j]),(ka,k.transpose(1,2)[:,i:j]),
                        (va,v.transpose(1,2)[:,a]),(ga,g[:,:,a]),(ba,beta[:,:,a]),
                        (kw["initial_state"],h[:,a].transpose(-1,-2))):
                self.assertTrue(x.is_contiguous() and torch.equal(x,y))
            self.assertEqual(kw["layout"],"BNSD")
            self.assertEqual(kw["cu_seqlens"],preb.cu_seqlens_host)
            self.assertEqual(kw["chunk_indices"],preb.chunk_indices_chunk64_host)
            self.assertTrue(kw["output_final_state"] and kw["disable_recompute"])
            self.assertFalse(kw["use_qk_l2norm_in_kernel"] or kw["state_v_first"])
            return va.transpose(1,2),kw["initial_state"]
        for arm,expected in (("H",[(0,4)]),("S",[(0,2),(2,4)]),
                             ("P",["wait",(2,4),(0,2),"join","wait"])):
            events=[]
            out,last=f.by_heads(t,lambda x:x,op,preb,.5,side,arm,q,k,v,g,beta,h)
            self.assertTrue(torch.equal(out,v) and torch.equal(last,h))
            self.assertEqual(events,expected)

    def test_gate_and_paired_order(self):
        for fault in ("none","peak","device","wall","order_bias","drift"):
            warm,series=blocks(2),blocks(12)
            for b in series:
                p=next(x for x in b if x["arm"]=="P")
                if fault=="peak":
                    p["peak"]+=1
                if fault in ("device","wall"):
                    p[fault]+=1
                if fault=="order_bias":
                    # Preserve a good overall median even though one order loses.
                    p["device"]=188 if b[0]["arm"] in "SP" else 10
            if fault=="drift":
                warm[0][2]["same"][2][1]=False
            result=f.verdict(initial(),warm,series)
            self.assertEqual(result["advance"],fault=="none",fault)
            self.assertEqual(result["exact"],fault!="drift",fault)
            if fault=="order_bias":
                self.assertGreater(result["device"]["pairs"]["HP"]["saved"],87)

    def test_preflight_and_invalid_evidence(self):
        for key in "HSP":
            for col in range(2):
                counts=initial()
                counts[key][1][col]=1
                self.assertEqual(f.verdict(counts,[],[]),dict(exact=False,advance=False))
                with self.assertRaises(ValueError):
                    f.verdict(counts,blocks(2),blocks(12))
        counts=initial()
        counts["A"][3][1]=1
        with self.assertRaises(ValueError):
            f.verdict(counts,[],[])
        for fault in ("order","clock","coverage","type"):
            series=blocks(12)
            if fault=="order":
                series[0].reverse()
            if fault=="clock":
                series[0][1]["wall"]=float("nan")
            if fault=="coverage":
                series.pop()
            if fault=="type":
                series[0][1]["same"][0][0]=1
            with self.assertRaises(ValueError):
                f.verdict(initial(),blocks(2),series)

    def test_audit_recomputes(self):
        frames,cases=[],[]
        for step in (531,563):
            paths=[(Path(f"s{step}l{i}"),dict(out={"bytes":8},last={"bytes":8})) for i in range(4)]
            frames.append((dict(step=step),paths))
            start,warm,timed=initial(),blocks(2),blocks(12)
            cases.append(dict(step=step,initial=start,frames=[p.name for p,_ in paths],
                              warm=warm,blocks=timed,unchanged=True,op="fla_npu.call",
                              **f.verdict(start,warm,timed)))
        data=dict(plan=f.PLAN,rank=1,physical=3,events="pin",cases=cases,formal=False,
                  numerical_gate_passed=False,torch="2.10.0+cpu",torch_npu="2.10.0.post7",exact=True)
        def strict_zip(*rows,strict=False):
            if strict:
                self.assertEqual(len(set(map(len,rows))),1)
            return zip(*rows)
        with patch.object(f,"dataset",return_value=frames),patch.object(f,"zip",strict_zip,create=True):
            self.assertTrue(f.audit(data,Path("source"),1,"pin")["advance"])
            cases[1]["device"]["pairs"]["HP"]["saved"]+=1
            with self.assertRaises(ValueError):
                f.audit(data,Path("source"),1,"pin")


if __name__=="__main__":
    unittest.main()
