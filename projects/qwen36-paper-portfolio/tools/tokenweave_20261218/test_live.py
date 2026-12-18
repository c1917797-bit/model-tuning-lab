"""Exercise the private FX proxy with real CPU BF16 values and logical queues."""
from types import FunctionType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_weave import CPU, check_bits, inputs
import tw_live as live


def fx(d,wrong_residual=False):
    # Exercise packet and .default call forms. Only this function gets the proxy.
    v = torch.ops.vllm
    norm = torch.ops._C_ascend.npu_add_rms_norm_bias
    a = v.unquantized_gemm.default(d["x"], d["wo"], None)
    a = v.all_reduce(a, group_name="tp:0")
    h, _, r = norm.default(a, d["res"], d["w1"], None, 1e-6)
    u = v.unquantized_gemm(h, d["wup"], None)
    y = torch.ops.npu.npu_swiglu.default(u)
    z = v.unquantized_gemm.default(y, d["wd"], None)
    z = v.all_reduce.default(z, "tp:0")
    h, _, r = norm(z, a if wrong_residual else r, d["w2"], None, 1e-6)
    q = v.unquantized_gemm(h, d["wq"], None)
    return {"norm2":h, "res2":r, "q":q}


class Graph:
    config = {"force_eager": True}

    def __init__(self, fn):
        self.fx_forward = fn

    def fx_run_eagerly(self, *args, **kw):
        return self.fx_forward(*args, **kw)


def packet(fn):
    fn.default = fn
    return fn


def fixture(d, verify=True):
    cpu = CPU(d)
    t = cpu.torch
    t.bfloat16, t.int16, t.isfinite = torch.bfloat16, torch.int16, torch.isfinite
    t.npu.is_current_stream_capturing = lambda: False

    @packet
    def norm(a, r, w, bias, eps):
        if bias is not None or eps != 1e-6:
            raise AssertionError("norm signature")
        h, res = cpu.norm(a, r, w)
        return h, None, res

    @packet
    def reduce(x, group_name):
        if group_name != "tp:0":
            raise AssertionError("unexpected group")
        return cpu.ar(x)

    @packet
    def linear(x, w, bias):
        if bias is not None:
            raise AssertionError("GEMM bias")
        return cpu.linear(x, w)

    t.ops = NS(vllm=NS(unquantized_gemm=linear, all_reduce=reduce),
               npu=NS(npu_swiglu=packet(lambda x:cpu.act(x))),
               _C_ascend=NS(npu_add_rms_norm_bias=norm))
    fn = FunctionType(fx.__code__, {"torch":t}, fx.__name__, fx.__defaults__)
    mapping = {d["wo"].data_ptr():(0, d["wup"].data_ptr(), d["wd"].data_ptr(), d["wq"])}
    order = live.flow.indices(torch, "cpu", 80, 44)
    block = live.Block(t, NS(unique_name="tp:0"), mapping, 80, order, 44, cpu.comm, verify)
    return cpu, block, fn


class Live(unittest.TestCase):
    def setUp(self):
        context = patch.object(torch.Tensor,"record_stream",lambda tensor, stream:None)
        context.start()
        self.addCleanup(context.stop)

    def test_exact_handback_and_no_extra_ops(self):
        for verify in (True, False):
            d = inputs(80)
            cpu, block, fn = fixture(d, verify)
            ref = fn(d)
            native = [name for name,_,n in cpu.calls if n==80]
            cpu.calls.clear()
            got = live.private_copy(fn, block)(d)
            self.assertIsNone(block.phase)
            self.assertEqual(block.done,[0])
            self.assertIs(fn.__globals__["torch"],cpu.torch)
            check_bits(self, got, ref)
            for op, count in (("wo",1),("wup",1),("wd",1),("wq",1),("act",1),
                              ("ar",2),("norm",2)):
                lengths = [n for name,_,n in cpu.calls if name == op]
                self.assertEqual([n for n in lengths if n!=80],[44,36]*count,op)
            self.assertEqual([name for name,_,n in cpu.calls if n==80],native if verify else [])
            self.assertEqual([bool(v) for v in block.flags],[True]*3 if verify else [])
            self.assertIs(cpu.active,cpu.main)

    def test_non_target_uses_original(self):
        d = inputs(80)
        cpu, block, fn = fixture(d)
        block.mapping.clear()
        ref = fn(d)
        expected = list(cpu.calls)
        cpu.calls.clear()
        with patch.object(live.flow,"compute",side_effect=AssertionError("unexpected interception")):
            check_bits(self,live.private_copy(fn,block)(d),ref)
        self.assertEqual(cpu.calls,expected)
        self.assertEqual(block.done,[])
        self.assertIsNone(block.phase)

    def test_wrong_operation_and_collective_are_rejected(self):
        def forbidden(*args,**kw):
            raise AssertionError("unexpected native fallback")
        d = inputs(80)
        _, block, _ = fixture(d,verify=False)
        token = block.gemm(forbidden,d["x"],d["wo"],None)
        with self.assertRaisesRegex(RuntimeError,"collective"):
            block.reduce(forbidden,token,"tp:7")
        with self.assertRaisesRegex(RuntimeError,"activation"):
            block.swiglu(forbidden,token)
        token=block.reduce(forbidden,token,"tp:0")
        with self.assertRaisesRegex(RuntimeError,"AddNorm"):
            block.norm(forbidden,d["x"],d["res"],d["w1"],None,1e-6)
        token,_,_=block.norm(forbidden,token,d["res"],d["w1"],None,1e-6)
        with self.assertRaisesRegex(RuntimeError,"gate"):
            block.gemm(forbidden,token,d["wd"],None)
        token=block.gemm(forbidden,token,d["wup"],None)
        token=block.swiglu(forbidden,token)
        with self.assertRaisesRegex(RuntimeError,"down"):
            block.gemm(forbidden,token,d["wup"],None)
        token=block.gemm(forbidden,token,d["wd"],None)
        token=block.reduce(forbidden,token,"tp:0")
        with self.assertRaisesRegex(RuntimeError,"residual"):
            block.norm(forbidden,token,d["res"],d["w2"],None,1e-6)
        self.assertEqual(block.done,[])

    def test_wrong_next_weight_and_incomplete_chain_restore_graph(self):
        d = inputs(80)
        _, block, fn = fixture(d)
        original = Graph.fx_run_eagerly
        graph = Graph(fn)
        with self.assertRaisesRegex(RuntimeError,"next projection"):
            block.run(Graph,lambda:graph.fx_run_eagerly(dict(d,wq=d["wq"].clone())))
        self.assertIs(Graph.fx_run_eagerly,original)
        self.assertIs(graph.fx_forward,fn)
        self.assertEqual(block.done,[])
        _, partial, fn = fixture(d)
        with self.assertRaisesRegex(RuntimeError,"FX coverage"):
            partial.run(Graph,lambda:Graph(fn).fx_run_eagerly(d))
        self.assertIs(Graph.fx_run_eagerly,original)

    def test_bad_arguments_rejected_before_skip(self):
        def forbidden(*args,**kw):
            raise AssertionError("unexpected native fallback")
        d=inputs(80)
        _,block,_=fixture(d,verify=False)
        with self.assertRaisesRegex(RuntimeError,"GEMM bias"):
            block.gemm(forbidden,d["x"],d["wo"],d["w1"])
        with self.assertRaisesRegex(RuntimeError,"GEMM bias"):
            block.gemm(forbidden,d["x"],d["wo"],bias=d["w1"])
        token=block.gemm(forbidden,d["x"],d["wo"],None)
        token=block.reduce(forbidden,token,"tp:0")
        for args,kw in (((d["w2"],1e-6),{}),((None,1e-5),{}),((),{"bias":d["w2"]}),
                        ((),{"epsilon":1e-5}),((),{"eps":1e-5})):
            with self.assertRaisesRegex(RuntimeError,"AddNorm arguments"):
                block.norm(forbidden,token,d["res"],d["w1"],*args,**kw)
        token,_,_=block.norm(forbidden,token,d["res"],d["w1"],None,1e-6)
        with self.assertRaisesRegex(RuntimeError,"GEMM bias"):
            block.gemm(forbidden,token,d["wup"],bias=d["w1"])
        token=block.gemm(forbidden,token,d["wup"],None)
        with self.assertRaisesRegex(RuntimeError,"activation dimension"):
            block.swiglu(forbidden,token,0)
        with self.assertRaisesRegex(RuntimeError,"activation dimension"):
            block.swiglu(forbidden,token,dim=0)
        self.assertEqual(block.phase,"activation")
        self.assertEqual(block.done,[])

    def test_complete_repeated_private_graph(self):
        d=inputs(80)
        cpu,block,fn=fixture(d)
        ref=fn(d)
        graph=Graph(fn)
        old=Graph.fx_run_eagerly
        layers=[]
        for i in range(63):
            local=dict(d,wo=d["wo"].clone())
            block.mapping[local["wo"].data_ptr()]=(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
            layers.append(local)
        def run():
            for local in layers:
                cpu.d=local
                result=graph.fx_run_eagerly(local)
                check_bits(self,result,ref)
            return result
        check_bits(self,block.run(Graph,run),ref)
        self.assertEqual(block.done,list(range(63)))
        self.assertEqual([bool(v) for v in block.flags],[True]*189)
        self.assertIs(Graph.fx_run_eagerly,old)
        self.assertIs(graph.fx_forward,fn)

    def test_reject_reusing_first_reduction_as_second_residual(self):
        for verify in (True,False):
            with self.subTest(verify=verify):
                d=inputs(80)
                _,block,fn=fixture(d,verify)
                with self.assertRaisesRegex(RuntimeError,"residual"):
                    live.private_copy(fn,block)(d,wrong_residual=True)
                self.assertEqual(block.done,[])

    def test_measure_waits_once_per_prior_layer(self):
        d=inputs(80)
        cpu,block,fn=fixture(d,False)
        generated=live.private_copy(fn,block)
        waits=[]
        kind=type(cpu.torch.npu.Event())
        def host_wait(marker):
            self.assertIs(marker.sender,cpu.main)
            self.assertIs(marker,block.previous_output)
            waits.append(marker)
        with patch.object(kind,"synchronize",host_wait,create=True):
            for i in range(4):
                layer=dict(d,wo=d["wo"].clone())
                cpu.d=layer
                block.mapping[layer["wo"].data_ptr()]=(i,d["wup"].data_ptr(),d["wd"].data_ptr(),d["wq"])
                check_bits(self,generated(layer),fn(layer))
                self.assertEqual(len(waits),i)
        self.assertEqual(len(set(waits)),3)
        self.assertEqual(block.flags,[])

    def test_oracle_scratch_lifetime(self):
        import weakref
        refs=[]
        class Buffer:
            pass
        def alloc(n,*,dtype,device):
            self.assertEqual((n,dtype,device),(8064*5120*32,"bytes","logical"))
            buf=Buffer()
            refs.append(weakref.ref(buf))
            return buf
        def original(obj,fail):
            self.assertIsNotNone(refs[-1]())
            if fail:
                raise RuntimeError("interrupt")
            return 25
        runner=NS(max_num_tokens=8192,device="logical")
        f=live.with_oracle_workspace(original,NS(uint8="bytes",empty=alloc))
        with patch("builtins.print"):
            self.assertEqual(f(runner,False),25)
            self.assertIsNone(refs[-1]())
            with self.assertRaisesRegex(RuntimeError,"interrupt"):
                f(runner,True)
            self.assertIsNone(refs[-1]())

    def test_verifier_detects_native_only_wq_bit_flip(self):
        # Perturb only the operator captured by FX. Both unsplit and split
        # functional.linear stay untouched, so recomputing that helper for the
        # reference would fail this negative control.
        d=inputs(80)
        cpu,block,fn=fixture(d)
        ops=cpu.torch.ops.vllm
        original=ops.unquantized_gemm
        calls=[]
        @packet
        def native_only(x,w,bias):
            output=original(x,w,bias)
            calls.append((w.data_ptr(),len(x)))
            if w.data_ptr()==d["wq"].data_ptr():
                output.view(torch.int16)[0,0]^=1
            return output
        with patch.object(ops,"unquantized_gemm",native_only):
            live.private_copy(fn,block)(d)
        self.assertEqual([bool(v) for v in block.flags],[True,True,False])
        self.assertEqual(calls,[(d[k].data_ptr(),80) for k in ("wo","wup","wd","wq")])

    def test_verifier_records_corrupt_output(self):
        d=inputs(80)
        _, block, fn=fixture(d)
        compute=live.flow.compute
        def corrupt(*args,**kw):
            result=compute(*args,**kw)
            if len(args)>4:
                result["q"].view(torch.int16)[0,0]^=1
            return result
        with patch.object(live.flow,"compute",side_effect=corrupt):
            live.private_copy(fn,block)(d)
        self.assertEqual([bool(v) for v in block.flags],[True,True,False])


if __name__=="__main__":
    unittest.main()
