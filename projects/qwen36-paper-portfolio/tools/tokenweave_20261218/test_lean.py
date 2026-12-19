"""CPU logical time, explicit storage and bitwise tests for tw_lean."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import tw_lean as lean
import tw_stream as ref
from test_weave import CPU, check_bits, inputs
import test_live


class Lean(unittest.TestCase):
    def execute(self, d, k, asynchronous, trace=False):
        cpu = CPU(d)
        profile = {}
        order = lean.indices(torch, "cpu", len(d["x"]), k)
        stream = cpu.comm if asynchronous else None
        with patch.object(torch.Tensor,"record_stream",side_effect=AssertionError("unexpected record_stream")):
            result = lean.compute(cpu.torch,d,cpu.ar,cpu.norm,order,k,stream,trace,profile)
        return cpu,result,profile

    def test_exact_handback(self):
        for n,k,width in ((72,36,5),(80,44,7),(81,48,7)):
            d = inputs(n,width)
            original = {key:t.clone() for key,t in d.items()}
            native = CPU(d).compute()
            for async_mode in (True,False):
                cpu,result,_ = self.execute(d,k,async_mode)
                self.assertEqual(list(result),["res2","norm2","q"])
                check_bits(self,result,native)
                check_bits(self,d,original)
                self.assertEqual([m for op,_,m in cpu.calls if op=="ar"],[k,n-k,k,n-k])
                self.assertIs(cpu.active,cpu.main)

    def test_lifetimes_and_overlap(self):
        d = inputs(80)
        with patch.object(lean,"RESTORE","copy"):
            cpu,_,events = self.execute(d,44,True)
        self.assertEqual(cpu.main.waits,[6,9,16,23])
        self.assertEqual(cpu.comm.waits,[3,6,13,20,26,26])
        self.assertEqual(len(events),20)
        for comm,compute in (("ar1.0","o.1"),("ar1.1","mlp.0"),
                             ("ar2.0","mlp.1"),("ar2.1","q.0")):
            start,end=events[comm+".start"],events[comm+".end"]
            begin,finish=events[compute+".start"],events[compute+".end"]
            self.assertIs(start.sender,cpu.comm)
            self.assertIs(begin.sender,cpu.main)
            self.assertLess(max(start.time,begin.time),min(end.time,finish.time))

    def test_select_releases_after_last_read(self):
        for n,k in ((80,44),(72,36)):
            d=inputs(n)
            with patch.object(lean,"RESTORE","select"):
                cpu,out,_=self.execute(d,k,True)
            check_bits(self,out,CPU(d).compute())
            self.assertEqual(cpu.main.waits,[6,9,16,23])
            self.assertEqual(cpu.comm.waits,[3,6,13,20,26,26])

    def test_owner_reuse_waits_for_last_other_stream_read(self):
        from weakref import finalize
        for mode in ("copy","select"):
            d=inputs(80)
            order=lean.indices(torch,"cpu",80,44)
            cpu=CPU(d)
            leases=[]
            def producer(a):
                owner=cpu.main
                threshold=cpu.comm.clock+3  # AR then AddNorm
                finalize(a,lambda:leases.append(("ar",owner.clock,threshold)))
                return cpu.ar(a)
            def normalize(y,res,w):
                u,r=cpu.norm(y,res,w)
                if w is d["w2"]:
                    owner=cpu.comm
                    # The restore of every field must follow both projections.
                    required=26
                    for x in (u,r):
                        finalize(x,lambda:leases.append(("norm2",owner.clock,required)))
                return u,r
            with patch.object(lean,"RESTORE",mode):
                lean.compute(cpu.torch,d,producer,normalize,order,44,cpu.comm)
            self.assertEqual(len(leases),8)
            for op,release,ready in leases:
                self.assertGreaterEqual(release,ready,(mode,op))

    def test_rejection_restores_stream_and_does_not_retry(self):
        cpu = CPU(inputs(80))
        order = lean.indices(torch,"cpu",80,44)
        with patch.object(cpu,"ar",side_effect=RuntimeError("test rejection")) as ar:
            with self.assertRaisesRegex(RuntimeError,"test rejection"):
                lean.compute(cpu.torch,cpu.d,cpu.ar,cpu.norm,order,44,cpu.comm)
            self.assertEqual(ar.call_count,1)
        self.assertIs(cpu.active,cpu.main)
        self.assertEqual(cpu.main.waits,[3])
        self.assertEqual(cpu.comm.waits,[3,3])

    def test_live_fixture(self):
        for verify in (True,False):
            d = inputs(80)
            cpu,block,fn = test_live.fixture(d,verify)
            expected=fn(d)
            with patch.object(test_live.live,"flow",lean):
                got=test_live.live.private_copy(fn,block)(d)
            self.assertEqual(block.done,[0])
            self.assertEqual([bool(x) for x in block.flags],[True,True,True] if verify else [])
            check_bits(self, got, expected)

    def test_legacy_trace_and_control(self):
        d = inputs(80)
        order=lean.indices(torch,"cpu",80,44)
        native = CPU(d).compute()
        for split in (False,True):
            cpu = CPU(d)
            got=lean.compute(cpu.torch,d,cpu.ar,cpu.norm,order if split else None,44,None,True)
            self.assertEqual(list(got),list(lean.FIELDS))
            check_bits(self,got,native)


class Data:
    """One explicit storage. Splits return views that keep the parent alive."""
    def __init__(self, meter, rows, width, parent=None):
        self.meter = meter
        self.shape = rows,width
        self.parent = parent
        if parent is None:
            self.bytes = rows*width*2
            meter.live.add(self)
            meter.peak = max(meter.peak, sum(v.bytes for v in meter.live))

    def split(self,sizes,dim):
        if dim != 0 or sum(sizes) != len(self):
            raise AssertionError("invalid row split")
        return tuple(Data(self.meter,n,self.shape[1],self) for n in sizes)

    def new_empty(self,shape):
        return Data(self.meter,*shape)

    def index_copy_(self,dim,idx,src):
        if dim != 0 or len(idx) != len(src) or self.shape[1] != src.shape[1]:
            raise AssertionError("invalid row scatter")
        return self

    def __len__(self):
        return self.shape[0]


def footprint(kernel,n,q_width=4096):
    """Count live explicit BF16 activations for a no-trace call, including outputs.

    Assume out-of-place SUM, two outputs from norm, storage-sharing split,
    dense allocation and no hidden operator workspace or allocator rounding.
    Exclude caller inputs, weights, persistent indices and deferred NPU frees.
    This is not a measurement of physical memory or asynchronous liveness.
    """
    from weakref import WeakSet
    meter=NS(live=WeakSet(),peak=0,cat_bytes=0,max_gather=0)
    def cat(seq):
        out=Data(meter,sum(len(v) for v in seq),seq[0].shape[1])
        meter.cat_bytes+=out.bytes
        return out
    def select(x,dim,idx):
        if dim != 0:
            raise AssertionError("selection dimension")
        out=Data(meter,len(idx),x.shape[1])
        meter.max_gather=max(meter.max_gather,out.bytes)
        return out
    def norm(y,res,w):
        return Data(meter,len(y),5120),Data(meter,len(y),5120)
    t=NS(nn=NS(functional=NS(linear=lambda x,w:Data(meter,len(x),w))),
         ops=NS(npu=NS(npu_swiglu=lambda x:Data(meter,len(x),4352))),
         cat=cat,index_select=select)
    external=NS(live=WeakSet(),peak=0)
    d=dict(x=Data(external,n,1536),res=Data(external,n,5120),
           wo=5120,w1=5120,w2=5120,wup=8704,wd=5120,wq=q_width)
    k=((n+23)//24)*12
    order=ref.permutations(n,k)
    result=kernel.compute(t,d,lambda a:Data(meter,len(a),5120),norm,order,k)
    if sum(v.bytes for v in meter.live)!=sum(v.bytes for v in result.values()):
        raise AssertionError("accidentally retained storage")
    return meter.peak,meter.cat_bytes,meter.max_gather


class Budget(unittest.TestCase):
    def test_explicit_tensor_storage(self):
        for n in (7184,7200,8064):
            for q in (3584,4096):
                reference=footprint(ref,n,q)
                with patch.object(lean,"RESTORE","select"):
                    select=footprint(lean,n,q)
                with patch.object(lean,"RESTORE","copy"):
                    copy=footprint(lean,n,q)
                self.assertEqual(copy[1],0)
                self.assertEqual(select[1],reference[1])
                self.assertEqual(reference[1],n*(2*5120+q)*2)
                self.assertLess(copy[2],reference[2])
                self.assertLess(copy[0],reference[0])
                self.assertLess(select[0],reference[0])
                self.assertEqual(copy[0],select[0])
                k=((n+23)//24)*12
                self.assertEqual(copy[0],(4*n+k)*5120*2)


if __name__=="__main__":
    unittest.main()
