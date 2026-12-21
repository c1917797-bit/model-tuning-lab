"""CPU contract checks for the exact generated tw22stack projection."""
from hashlib import sha256
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import torch

import cross26
import smooth25
import test_xy23 as fixture
from test_weave import CPU, check_bits, inputs
import tri21_flow


class Cross(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Selection.setUpClass.__func__(cls)
        cls.raw=(cls.stack/"tw_lean.py").read_bytes()
        cls.src=cross26.projection(cls.raw)
        cls.live=(cls.stack/"tw_live.py").read_text()
        cls.mod=ModuleType("cross26_tw_lean")
        with patch.dict(sys.modules,{"tw_stream":cls.flow.reference}):
            exec(compile(cls.src,"<test-cross26>","exec"),vars(cls.mod))

    def test_binding(self):
        self.assertEqual(self.raw,(self.stack/"tw_lean.py").read_bytes())
        self.assertEqual(sha256(self.raw).hexdigest(),cross26.PARENT_LEAN)
        self.assertEqual(sha256(tri21_flow.LAYOUT.encode()).hexdigest(),cross26.TRI_LAYOUT)
        self.assertEqual(cross26.projection(self.raw),self.src)
        self.assertIn("cache[n]=flow.indices(",self.live)
        self.assertIn("k=((n+576)//1152)*384",self.live)
        self.assertIn("cache[n],k,stream,verify",self.live)
        for data in (self.src,self.raw+b"\n",self.raw.replace(b"inv",b"idx")):
            with self.assertRaisesRegex(ValueError,"sealed"):
                cross26.projection(data)
        with patch.object(self.mod,"permutations",return_value=([],[])):
            with self.assertRaisesRegex(ValueError,"selector"):
                self.mod.indices(torch,"cpu",7184,2304)

    @torch.inference_mode()
    def test_all_live_widths(self):
        for n in range(7168,8065,2):
            k=tri21_flow.width(n)
            idx,inv=self.mod.indices(torch,"cpu",n,k)
            binding=self.mod._cross_orders[n,k]
            self.assertIs(binding[0](),idx)
            self.assertIs(binding[1](),inv)
            spans=binding[2]
            reference=smooth25.mapping(self.flow,n,k)["logical"]
            self.assertEqual(list(map(list,spans)),reference,n)
            self.assertEqual(len(spans),36)
            pieces=idx.split([k,k,n-2*k])
            self.assertTrue(torch.equal(self.mod._cross_merge(torch,pieces,spans),torch.arange(n)))
            self.assertTrue(torch.equal(idx[inv],torch.arange(n)))
        del idx,inv,pieces
        self.assertIsNone(binding[0]())
        self.assertIsNone(binding[1]())

    def chain(self,f,n,k,foreign=False):
        data=inputs(n)
        cpu=CPU(data)
        t=cpu.torch
        merges=[]
        def join(parts,dim=0):
            self.assertIs(cpu.active,cpu.main)
            self.assertEqual(dim,0)
            self.assertTrue(all(x.is_contiguous() for x in parts))
            merges.append(len(parts))
            return torch.cat(parts,dim=dim)
        t.cat=join
        ids=f.indices(torch,"cpu",n,k)
        if foreign:
            ids=tuple(x.clone() for x in ids)
        outs=[]
        # First -> internal -> last ALT edge. The final residual is dense.
        for i in range(3):
            d=dict(data,packed_in=i>0,packed_out=i<2)
            if i:
                d["res"]=out["res2"]
            out=f.compute(t,d,cpu.ar,cpu.norm,ids,k,cpu.comm)
            self.assertEqual(list(out),["res2","norm2","q"])
            if i<2:
                edge=out["res2"]
                self.assertIs(type(edge),f.ResidualPieces)
                self.assertIs(edge.order,ids)
                self.assertIs(edge.stream,cpu.comm)
                self.assertEqual([len(x) for x in edge.chunks],[k,k,n-2*k])
                logical=torch.index_select(torch.cat(edge.chunks),0,ids[1])
            else:
                logical=out["res2"]
            # The unmodified next-layer BA sees the same dense logical rows.
            self.assertTrue(out["norm2"].is_contiguous())
            self.assertTrue(out["q"].is_contiguous())
            w=torch.arange(96,dtype=torch.float32).view(24,4)
            ba=torch.nn.functional.linear(out["norm2"].float(),w).bfloat16()
            outs.append(dict(out,res2=logical,ba=ba))
        events=[(name,s is cpu.main,i) for name,s,i in cpu.calls]
        return outs,events,merges

    def test_queue_and_alt_edges(self):
        for n in (7168,7184,7186,7188,7200,7218,7722,8064):
            k=tri21_flow.width(n)
            old,reference,ops=self.chain(self.flow,n,k)
            new,actual,joins=self.chain(self.mod,n,k)
            self.assertEqual(ops,[3]*7)
            self.assertEqual(joins,[36]*6+[3])
            self.assertEqual(actual,reference)
            for x,y in zip(new,old):
                check_bits(self,x,y)

    def test_parent_fallback(self):
        for n,k,foreign in ((7187,2304,False),(7184,2688,False),(7184,2304,True)):
            old,reference,_=self.chain(self.flow,n,k)
            new,actual,joins=self.chain(self.mod,n,k,foreign)
            self.assertEqual(joins,[3]*7)
            self.assertEqual(actual,reference)
            for x,y in zip(new,old):
                check_bits(self,x,y)
        d=inputs(80)
        cpu=CPU(d)
        check_bits(self,self.mod.compute(cpu.torch,d,cpu.ar,cpu.norm),
                   self.flow.compute(cpu.torch,d,cpu.ar,cpu.norm))

    def test_no_retry_after_merge_failure(self):
        n,k=7184,2304
        d=inputs(n)
        cpu=CPU(d)
        ids=self.mod.indices(torch,"cpu",n,k)
        with patch.object(self.mod,"_cross_merge",side_effect=RuntimeError("partial")) as call:
            with self.assertRaisesRegex(RuntimeError,"partial"):
                self.mod.compute(cpu.torch,d,cpu.ar,cpu.norm,ids,k,cpu.comm)
            self.assertEqual(call.call_count,1)
        self.assertEqual([z for name,q,z in cpu.calls if name=="ar"],[k,k,n-2*k]*2)
        self.assertEqual(cpu.main.clock,cpu.comm.clock)
