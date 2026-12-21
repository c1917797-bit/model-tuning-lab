"""CPU contract tests only. No NPU, vLLM imports, registration, or serving."""
import gc
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from torch import nn
import pack28 as p

SMALL = (8,4)
CPU = torch.device("cpu")


class GateWeight(nn.Parameter):
    pass


def target():
    gate=nn.Module()
    gate.weight=GateWeight(torch.arange(32,dtype=torch.bfloat16).reshape(SMALL),requires_grad=False)
    gate.weight[0,0]=-0.0
    gate.weight.loader_marker=object()
    block=nn.Module()
    block.mlp=nn.Module()
    block.mlp.gate_up_proj=gate
    return block


def model(wrapped=False):
    m=nn.Module()
    if wrapped:
        m.language_model=nn.Module()
    host=getattr(m,"language_model",m)
    host.model=nn.Module()
    host.model.layers=nn.ModuleList(target() for _ in range(64))
    m.mtp=nn.Module()
    m.mtp.extra=target()
    m.mtp.register_buffer("test",torch.ones(1))
    m.embedding=nn.Embedding(2,3)
    m.head=nn.Module()
    m.head.weight=m.embedding.weight  # unrelated tied weights must stay tied
    return m,host.model.layers


def weight(layers,i=0):
    return layers[i].mlp.gate_up_proj.weight


class SimulatedNPU:
    def __init__(self):
        self.nz=set()
        self.calls=[]
        self.sources=[]

    def get_npu_format(self,x):
        return 29 if x.data_ptr() in self.nz else 2

    def npu_format_cast(self,x,fmt):
        self.calls.append(fmt)
        if fmt==29:
            self.sources.append(weakref.ref(x))
        out=x.clone()
        if fmt==29:
            self.nz.add(out.data_ptr())
        return out


def get_model(*,vllm_config):
    vllm_config.log.append("native")
    return vllm_config.main


def loader(self, *, status=37):
    self.model=get_model(vllm_config=self.vllm_config)
    self.drafter.load_model()
    return status


class Pack(unittest.TestCase):
    def setUp(self):
        self.npu=SimulatedNPU()
        self.run_pack=lambda m:p._pack(m,torch,self.npu,CPU,SMALL)

    def test_real_gateup_shape_in_inference_mode(self):
        with torch.inference_mode():
            x=GateWeight(torch.zeros(p.SHAPE,dtype=torch.bfloat16),requires_grad=False)
            x[-1,-1]=-0.0
            before=p._span(x)
            self.assertEqual(before[1]-before[0],85*1024*1024)
            after=p._convert(x,torch,self.npu,p.SHAPE,CPU,{"main":before})
            self.assertFalse(p._overlap(before,after))
            self.assertEqual(self.npu.get_npu_format(x),29)
            self.assertEqual(x.view(torch.int16)[-1,-1].item(),-32768)
            self.assertIsNone(self.npu.sources[0]())

    def test_strict_scope_identity_roundtrip_and_release(self):
        for wrapped in (False,True):
            self.npu=SimulatedNPU()
            m,layers=model(wrapped)
            refs=[(id(weight(layers,i)),weight(layers,i).loader_marker) for i in range(64)]
            draws={name:(id(x),x.data_ptr(),x.detach().clone())
                   for name,x in m.named_parameters(remove_duplicate=False)}
            result=self.run_pack(m)
            self.assertEqual(p.SHAPE,(8704,5120))
            self.assertEqual(result["layers"],63)
            self.assertEqual(result["exact_roundtrips"],63)
            self.assertEqual(self.npu.calls,[29,2]*63)
            prefix="language_model." if wrapped else ""
            names=[prefix+f"model.layers.{i}.mlp.gate_up_proj.weight" for i in range(63)]
            self.assertEqual(result["names"],names)
            self.assertEqual(refs,[(id(weight(layers,i)),weight(layers,i).loader_marker) for i in range(64)])
            for name,x in m.named_parameters(remove_duplicate=False):
                obj,ptr,value=draws[name]
                self.assertEqual(obj,id(x))
                self.assertEqual(x.data_ptr()!=ptr,name in names)
                self.assertEqual(self.npu.get_npu_format(x),29 if name in names else 2)
                self.assertTrue(torch.equal(value.view(torch.int16),x.detach().view(torch.int16)))
            self.assertIs(m.embedding.weight,m.head.weight)
            self.assertEqual(json.loads(json.dumps(result)),result)
            gc.collect()
            self.assertTrue(all(ref() is None for ref in self.npu.sources))
            with self.assertRaisesRegex(RuntimeError,"format"):
                self.run_pack(m)

    def test_aliases_rejected_before_first_conversion(self):
        for kind in ("registered","buffer_slice","loose","other_layer","shared_module"):
            m,layers=model()
            w=weight(layers,60)
            if kind=="registered":
                m.mtp.alias=w
            elif kind=="buffer_slice":
                m.mtp.register_buffer("slice",w.detach()[1:])
            elif kind=="loose":
                m.extra={"views":[w.detach()]}
            elif kind=="other_layer":
                layers[2].mlp.gate_up_proj.weight=nn.Parameter(w.detach(),requires_grad=False)
            else:
                m.extra=layers[60]
            with self.subTest(kind=kind), self.assertRaisesRegex(RuntimeError,"alias"):
                self.run_pack(m)
            self.assertFalse(self.npu.calls)

    def test_schema_or_source_rejected_without_writes(self):
        for kind in ("count","name","dtype","shape","format","offset","grad","last","renamed"):
            m,layers=model()
            q=weight(layers,57)
            if kind=="count":
                del layers[-1]
            elif kind=="name":
                layers[57].mlp.gate_up_proj.get_parameter=lambda name:None
                m.get_parameter=lambda name:weight(layers,62)
            elif kind=="dtype":
                q.data=q.float()
            elif kind=="shape":
                q.data=q.reshape(4,8)
            elif kind=="format":
                self.npu.nz.add(q.data_ptr())
            elif kind=="offset":
                q.data=torch.zeros((9,4),dtype=q.dtype)[1:]
            elif kind=="grad":
                q.requires_grad_(True)
            elif kind=="last":
                weight(layers,63).data=q.float()
            else:
                original=m.named_parameters
                m.named_parameters=lambda **kw:((k.replace("layers.57","layers.99"),v)
                                               for k,v in original(**kw))
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                self.run_pack(m)
            self.assertFalse(self.npu.calls)
            self.npu.nz.clear()

    def test_bad_cast_does_not_commit_layer_or_continue(self):
        for reason in ("zero_sign","identity","fmt","rollback_alias","failure"):
            self.npu=SimulatedNPU()
            m,layers=model()
            initial=weight(layers).data_ptr()
            original=self.npu.npu_format_cast
            def cast(x,fmt):
                if reason=="failure":
                    raise RuntimeError("operator failure")
                if reason=="identity":
                    self.npu.nz.add(x.data_ptr())
                    return x
                if reason=="fmt":
                    return x.clone()
                result=original(x,fmt)
                if fmt==2:
                    if reason=="zero_sign":
                        result[0,0]=0.0
                    if reason=="rollback_alias":
                        return weight(layers).detach()
                return result
            with self.subTest(reason=reason),patch.object(self.npu,"npu_format_cast",cast), \
                 self.assertRaises(RuntimeError):
                self.run_pack(m)
            self.assertEqual(weight(layers).data_ptr(),initial)
            self.assertLessEqual(len(self.npu.calls),2)

    def test_hard_failure_during_conversion_propagates(self):
        m,layers=model()
        original=self.npu.npu_format_cast
        def fail(x,fmt):
            if len(self.npu.calls)==3:
                raise RuntimeError("late failure")
            return original(x,fmt)
        with patch.object(self.npu,"npu_format_cast",fail),self.assertRaisesRegex(RuntimeError,"late failure"):
            self.run_pack(m)
        self.assertEqual(self.npu.calls,[29,2,29])
        self.assertEqual(self.npu.get_npu_format(weight(layers,1)),2)

    def test_untouched_registration_checked(self):
        m,_=model()
        original=self.npu.npu_format_cast
        def tamper(x,fmt):
            if not self.npu.calls:
                m.mtp.test=m.mtp.test.clone()
            return original(x,fmt)
        with patch.object(self.npu,"npu_format_cast",tamper),self.assertRaisesRegex(RuntimeError,"drift"):
            self.run_pack(m)


class Loader(unittest.TestCase):
    def setUp(self):
        self.log=[]
        self.main=object()
        self.config=SimpleNamespace(log=self.log,main=self.main)
        def drafter():
            self.assertIs(loader.__globals__["get_model"],get_model)
            self.log.append("drafter")
            get_model(vllm_config=self.config)
        self.owner=SimpleNamespace(vllm_config=self.config,drafter=SimpleNamespace(load_model=drafter))

    def test_private_main_factory_only(self):
        def pack(m):
            self.assertIs(m,self.main)
            self.log.append("pack")
            return {"layers":63}
        method=p.wrap_load_model(loader,self.log.append)
        with patch.object(p,"pack",side_effect=pack):
            self.assertEqual(method(self.owner),37)
        self.assertEqual(self.log,["native","pack",{"layers":63},"drafter","native"])
        self.assertIs(self.owner.model,self.main)
        self.assertIs(loader.__globals__["get_model"],get_model)

    def test_abort_before_drafter_and_never_fallback(self):
        method=p.wrap_load_model(loader,self.log.append)
        with patch.object(p,"pack",side_effect=RuntimeError("refused")),self.assertRaisesRegex(RuntimeError,"refused"):
            method(self.owner)
        self.assertEqual(self.log,["native"])
        self.assertFalse(hasattr(self.owner,"model"))

    def test_reject_unsupported_or_rebound_loader(self):
        with self.assertRaisesRegex(RuntimeError,"unsupported loader"):
            p.wrap_load_model(lambda self:None,self.log.append)
        method=p.wrap_load_model(loader,self.log.append)
        with patch.dict(loader.__globals__,get_model=lambda:None),self.assertRaisesRegex(RuntimeError,"changed"):
            method(self.owner)
        def wrong(self):
            return get_model(vllm_config=object())
        with self.assertRaisesRegex(RuntimeError,"unexpected model"):
            p.wrap_load_model(wrong,self.log.append)(self.owner)
        self.assertFalse(self.log)


if __name__=="__main__":
    unittest.main()
