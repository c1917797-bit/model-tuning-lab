"""CPU contract tests for the two queues. Logical clocks do not measure NPU speed."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import tw_partition
import tw_weave as weave


class Event:
    def __init__(self, device, timing):
        self.device = device
        self.timing = timing
        self.sender = None
        self.time = None

    def record(self):
        if self.sender is not None:
            raise AssertionError("event reused")
        self.sender = self.device.current_stream()
        self.time = self.sender.clock


class Queue:
    def __init__(self, device):
        self.device = device
        self.clock = 0
        self.waits = []

    def wait_event(self, event):
        if self is not self.device.active or event.sender in (None, self) or event.timing:
            raise AssertionError("invalid wait")
        self.clock = max(self.clock, event.time)
        self.waits.append(event.time)
        self.device.calls.append(("wait", self, event.time))


class CPU:
    def __init__(self, d):
        self.d = d
        self.main = self.active = Queue(self)
        self.comm = Queue(self)
        self.calls = []
        self.leases = []
        self.torch = SimpleNamespace(
            npu=self, nn=SimpleNamespace(functional=SimpleNamespace(linear=self.linear)),
            ops=SimpleNamespace(npu=SimpleNamespace(npu_swiglu=self.act)),
            index_select=torch.index_select, cat=torch.cat)

    def current_stream(self):
        return self.active

    def Event(self, enable_timing=False):
        return Event(self, enable_timing)

    @contextmanager
    def stream(self, stream):
        previous, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = previous

    def op(self, name, x, duration):
        self.calls.append((name, self.active, len(x)))
        self.active.clock += duration

    def linear(self, x, w):
        name = next(k for k in ("wo", "wup", "wd", "wq") if w is self.d[k])
        self.op(name, x, 3)
        return torch.nn.functional.linear(x.float(), w.float()).bfloat16()

    def act(self, x):
        self.op("act", x, 1)
        a,b = x.float().chunk(2,dim=-1)
        return (torch.nn.functional.silu(a)*b).bfloat16()

    def ar(self, x):
        self.op("ar", x, 2)
        return x.mul(2)

    def norm(self, y, r, w):
        self.op("norm", y, 1)
        res = y+r
        f = res.float()
        return ((f * torch.rsqrt(f.square().mean(-1, keepdim=True)+1e-6))*w).bfloat16(),res

    def compute(self, k=None, overlap=False, trace=True, profile=None):
        def record(tensor, stream):
            self.leases.append((tensor.data_ptr(), stream))
        order = None if k is None else weave.indices(torch,"cpu",len(self.d["x"]),k)
        with patch.object(torch.Tensor,"record_stream",record):
            return weave.compute(self.torch, self.d, self.ar, self.norm, order, k,
                                 self.comm if overlap else None, trace, profile)


def inputs(n, width=5):
    generator = torch.Generator().manual_seed(483)
    def draw(*shape):
        return (torch.randn(*shape,generator=generator)/4).bfloat16()
    return dict(x=draw(n,3),res=draw(n,4),wo=draw(4,3),w1=draw(4),
                wup=draw(8,4),wd=draw(4,4),w2=draw(4),wq=draw(width,4))


def check_bits(test, got, ref):
    for key, x in got.items():
        y = ref[key]
        test.assertEqual(x.shape, y.shape)
        test.assertEqual(x.dtype, torch.bfloat16)
        test.assertTrue(torch.isfinite(x).all(), key)
        test.assertTrue(torch.equal(x.contiguous().view(torch.int16),
                                    y.contiguous().view(torch.int16)), key)


class Pipeline(unittest.TestCase):
    def test_native_boundaries_and_whole_rows(self):
        # Actual boundaries verified on the original TP4 reference shapes.
        zones = {7184:[0,3065216,6130432,9195520,12260736,15325952,18391040,
                       21456256,24521472,27586560,30651776,33716992,36782080],
                 7200:[i*3072000 for i in range(13)]}
        for n,b in zones.items():
            for k in tw_partition.cuts(n):
                with self.subTest(n=n,k=k):
                    self.assertIn(k,weave.cuts(n))
                    self.assertEqual(weave.permutations(n,k)[0],tw_partition.rows(n,k,b))

    def test_all_selected_cuts_are_bijections(self):
        for n in (48,49,71,72,1536,7168,7184,7199,7200,7680,8064):
            cuts=weave.cuts(n)
            self.assertTrue(cuts)
            self.assertEqual(len(set(cuts)),len(cuts))
            for k in cuts:
                with self.subTest(n=n,k=k):
                    p,inv=weave.permutations(n,k)
                    self.assertEqual([p[j] for j in inv],list(range(n)))
                    self.assertEqual([inv[j] for j in p],list(range(n)))
                    segment=p[:k] if k%12==0 else p[k:]
                    width=len(segment)//12
                    for j in range(12):
                        chunk=segment[j*width:(j+1)*width]
                        self.assertTrue(all(j*n<=i*12 and (i+1)*12<=(j+1)*n for i in chunk))

    def test_bad_cuts(self):
        for n,k in [(7184,3592),(7200,3664),(48,0),(48,48),(48,-12),(48,60)]:
            with self.assertRaises(ValueError):
                weave.permutations(n,k)

    def test_bits_and_full_output_order(self):
        for n,k,width in ((72,36,5),(80,44,7),(81,48,7)):
            with self.subTest(n=n,k=k):
                d=inputs(n,width)
                original={key:x.clone() for key,x in d.items()}
                native=CPU(d).compute()
                self.assertEqual(tuple(native),weave.FIELDS)
                for overlap in (False,True):
                    for trace in (False,True):
                        cpu=CPU(d)
                        result=cpu.compute(k,overlap,trace)
                        self.assertEqual(tuple(result),weave.FIELDS if trace else ("res2","norm2","q"))
                        check_bits(self,result,native)
                        check_bits(self,d,original)
                        self.assertEqual([rows for op,_,rows in cpu.calls if op=="ar"],
                                         [k,n-k,k,n-k])
                        self.assertIs(cpu.active,cpu.main)

    def test_signed_zero_and_nonfinite_fail(self):
        zero=torch.zeros(1,dtype=torch.bfloat16)
        for bad in (-zero, zero+float("nan"), zero+float("inf")):
            with self.assertRaises(AssertionError):
                check_bits(self,{"q":bad},{"q":zero})

    def test_wait_dependencies_and_overlap(self):
        cpu=CPU(inputs(80))
        events={}
        cpu.compute(44,True,True,events)
        self.assertEqual(cpu.comm.waits,[3,6,13,20])
        self.assertEqual(cpu.main.waits,[6,9,16,23])
        self.assertEqual([name for name,queue,_ in cpu.calls if queue is cpu.main],
                         ["wo","wo","wait","wup","act","wd","wait","wup","act","wd",
                          "wait","wq","wait","wq"])
        self.assertEqual([name for name,queue,_ in cpu.calls if queue is cpu.comm],
                         ["wait","ar","norm"]*4)
        self.assertEqual(len(events),20)
        for comm,compute in (("ar1.0","o.1"),("ar1.1","mlp.0"),
                             ("ar2.0","mlp.1"),("ar2.1","q.0")):
            start,end=events[comm+".start"],events[comm+".end"]
            begin,finish=events[compute+".start"],events[compute+".end"]
            self.assertIs(start.sender,cpu.comm)
            self.assertIs(begin.sender,cpu.main)
            self.assertLess(max(start.time,begin.time),min(end.time,finish.time))
        self.assertEqual(sum(q is cpu.comm for _,q in cpu.leases),8)
        self.assertEqual(sum(q is cpu.main for _,q in cpu.leases),12)
        plain=CPU(inputs(80))
        plain.compute(44,True,False)
        self.assertEqual(sum(q is plain.main for _,q in plain.leases),8)

    def test_driver_prevents_partial_acceptance_and_timing_after_mismatch(self):
        import tw_pipeline as driver
        # The independent control path must reject even a single differing BF16 word.
        d=inputs(80)
        d.update(CPU(d).compute())
        cpu=CPU(d)
        cpu.torch.__dict__.update({k:getattr(torch,k) for k in (
            "int16","bfloat16","int32","tensor","equal","isfinite","stack","long")})
        cpu.synchronize=lambda: None
        dist=SimpleNamespace(all_reduce=lambda z:z.mul_(4 if z.dtype==torch.int32 else 2),
                             barrier=lambda:None)
        original=d["ar2"]
        d["ar2"]=original.clone()
        d["ar2"].view(torch.int16)[2,1]^=1
        result=driver.test_frame(cpu.torch,dist,d,cpu.comm,cpu.ar,cpu.norm)
        self.assertEqual(result,dict(baseline=["ar2"],trials=[]))
        d["ar2"]=original
        def split_failure(x):
            z=cpu.ar(x)
            if len(x)!=80:
                z.view(torch.int16)[0,0]^=1
            return z
        def record(tensor,stream):
            pass
        with patch.object(torch.Tensor,"record_stream",record):
            result=driver.test_frame(cpu.torch,dist,d,cpu.comm,split_failure,cpu.norm)
        self.assertEqual(result["baseline"],[])
        self.assertEqual([trial["cut"] for trial in result["trials"]],weave.cuts(80))
        for trial in result["trials"]:
            self.assertIn("ar1", trial["failed"])
            self.assertIn("ar1", trial["serial"])
            self.assertEqual(trial["samples"],[])

    def test_failed_collective_restores_stream_without_retry(self):
        cpu=CPU(inputs(80))
        failure=RuntimeError("test collective failed")
        with patch.object(cpu,"ar",side_effect=failure) as call:
            with self.assertRaisesRegex(RuntimeError,"test collective failed"):
                cpu.compute(44,True)
            self.assertEqual(call.call_count,1)
            self.assertIs(cpu.active,cpu.main)


if __name__=="__main__":
    unittest.main()
