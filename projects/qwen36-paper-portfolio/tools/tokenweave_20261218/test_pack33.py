"""Host contracts only. Small CPU tensors do not establish device equivalence."""
from copy import deepcopy
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import pack33 as p

SMALL = {"o":(6,2),"g":(8,6),"d":(6,4),"q":(5,6),"qz":(7,6),"ba":(2,6)}
CPU = torch.device("cpu")


class Weight(nn.Parameter):
    pass


def proj(key):
    mod = nn.Module()
    rows,cols = SMALL[key]
    w = torch.arange(rows*cols,dtype=torch.bfloat16).reshape(rows,cols)
    w[0,0] = -0.0
    mod.weight = Weight(w,requires_grad=False)
    mod.weight.loader = object()
    return mod


def build(wrapped=False):
    model = nn.Module()
    if wrapped:
        model.language_model = nn.Module()
    host = getattr(model,"language_model",model)
    host.model = nn.Module()
    layers = host.model.layers = nn.ModuleList()
    for i in range(64):
        block = nn.Module()
        block.mlp = nn.Module()
        block.mlp.gate_up_proj = proj("g")
        block.mlp.down_proj = proj("d")
        if i%4==3:
            block.self_attn = nn.Module()
            block.self_attn.o_proj = proj("o")
            block.self_attn.qkv_proj = proj("q")
        else:
            block.linear_attn = nn.Module()
            block.linear_attn.in_proj_qkvz = proj("qz")
            block.linear_attn.in_proj_ba = proj("ba")
            block.linear_attn.out_proj = proj("o")
        layers.append(block)
    model.mtp = proj("g")
    model.register_buffer("test",torch.ones(1))
    model.shared = nn.Module()
    model.shared.tied = model.mtp.weight
    return model,layers


class CastDouble:
    def __init__(self):
        self.nz = set()
        self.casts = []

    def get_npu_format(self,x):
        return 29 if x.data_ptr() in self.nz else 2

    def npu_format_cast(self,x,fmt):
        self.casts.append(fmt)
        y = x.clone()
        if fmt==29:
            self.nz.add(y.data_ptr())
        return y

    def memory_allocated(self):
        return 123

    def max_memory_allocated(self):
        return 456

    def synchronize(self):
        pass


def get_model(*,vllm_config):
    vllm_config.calls.append("native")
    return vllm_config.model


def loader(self,*,code=17):
    self.model = get_model(vllm_config=self.vllm_config)
    self.drafter.load_model()
    return code


class TestPack(unittest.TestCase):
    def setUp(self):
        self.ops = CastDouble()

    def convert(self,model):
        return p._pack(model,torch,self.ops,CPU,SMALL,self.ops)

    def test_scope_and_bytes(self):
        data = p._summary("",p.SHAPES)
        self.assertEqual(data["role_counts"],dict(o=63,g=63,d=63,q=16,qz=47))
        self.assertEqual(data["logical_weight_bytes"],(63*365-160)*524288)
        self.assertEqual(data["max_two_temporaries_bytes"],170*1024**2)
        self.assertEqual(data["names"][:4],[
            "model.layers.0.linear_attn.out_proj.weight","model.layers.0.mlp.gate_up_proj.weight",
            "model.layers.0.mlp.down_proj.weight","model.layers.1.linear_attn.in_proj_qkvz.weight"])
        self.assertEqual(data["names"][-1],"model.layers.63.self_attn.qkv_proj.weight")
        self.assertTrue(all("in_proj_ba" not in name for name in data["names"]))

    def test_serial_roundtrip_guards_and_reentry(self):
        for wrapped in (False,True):
            self.ops = CastDouble()
            with self.subTest(wrapped=wrapped),torch.inference_mode():
                model,_ = build(wrapped)
                before = {name:(id(w),w.loader,w.data_ptr(),w.detach().clone())
                          for name,w in model.named_parameters(remove_duplicate=False)}
                data = self.convert(model)
                self.assertEqual(self.ops.casts,[29,2]*252)
                self.assertEqual(data["source_storages_released"],252)
                self.assertEqual(len(data["protected_formats"]),52)
                for name,w in model.named_parameters(remove_duplicate=False):
                    ident,marker,ptr,copy = before[name]
                    self.assertEqual((id(w),w.loader),(ident,marker))
                    self.assertEqual(ptr!=w.data_ptr(),name in data["names"])
                    self.assertTrue(torch.equal(w.view(torch.int16),copy.view(torch.int16)))
                self.assertIs(model.shared.tied,model.mtp.weight)
                with self.assertRaisesRegex(RuntimeError,"format"):
                    self.convert(model)

    def test_receipt_recheck(self):
        data = self.convert(build()[0])
        data.update(index_sha256=p.INDEX,tp=4,rank=1,versions=["0.30.0","0.30.0"])
        with patch.object(p,"SHAPES",SMALL):
            self.assertTrue(p.verify_receipt(json.loads(json.dumps(data))))
            for key,val in (("rank",4),("prefix","invalid"),("index_sha256","x"),("weights",251),
                            ("source_storages_released",251),("protected_formats",[])):
                with self.subTest(k=key),self.assertRaises(RuntimeError):
                    p.verify_receipt(dict(data,**{key:val}))
            other = deepcopy(data)
            other["proof"][-1][-1] = False
            other["proof_sha256"] = p._digest(other["proof"])
            with self.assertRaisesRegex(RuntimeError,"proof"):
                p.verify_receipt(other)
            other = deepcopy(data)
            other["memory"]["allocated_after"] += 1
            with self.assertRaisesRegex(RuntimeError,"allocator"):
                p.verify_receipt(other)

    def test_early_reject_aliases_and_wrong_shape(self):
        for case in ("module","loose","buffer","registration","q_shape","ba_shape"):
            m,layers = build()
            w = layers[-1].self_attn.qkv_proj.weight
            if case=="module":
                m.shared.extra = layers[38]
            elif case=="registration":
                m.mtp.alias = w
            elif case=="loose":
                m.extra = [{"key":w.detach()[1:]}]
            elif case=="buffer":
                m.register_buffer("slice",w.detach()[1:])
            elif case=="q_shape":
                layers[-1].self_attn.qkv_proj = proj("qz")
            else:
                layers[0].linear_attn.in_proj_ba = proj("qz")
            with self.subTest(case=case),self.assertRaises(RuntimeError):
                self.convert(m)
            self.assertEqual(self.ops.casts,[])

    def test_external_nd_view_refused_before_next_tensor(self):
        m,layers = build()
        alias = layers[0].linear_attn.out_proj.weight.detach()[1:]
        with self.assertRaisesRegex(RuntimeError,"retained ND storage"):
            self.convert(m)
        self.assertEqual(self.ops.casts,[29,2])
        self.assertEqual(self.ops.get_npu_format(alias),2)

    def test_tamper_during_cast_never_accepted(self):
        for case in ("signed_zero","unpacked","buffer","retained_back","late_failure"):
            self.ops = CastDouble()
            m,_ = build()
            original = self.ops.npu_format_cast
            extra = []
            def cast(x,fmt):
                if case=="unpacked":
                    return x.clone()
                y = original(x,fmt)
                if fmt==2 and case=="signed_zero":
                    y[0,0]=0.0
                if fmt==2 and case=="retained_back":
                    extra.append(y.detach())
                if case=="buffer" and len(self.ops.casts)==1:
                    m.test = m.test.clone()
                if case=="late_failure" and len(self.ops.casts)==501:
                    raise RuntimeError("interrupted")
                return y
            with self.subTest(case=case),patch.object(self.ops,"npu_format_cast",cast),self.assertRaises(RuntimeError):
                self.convert(m)

    def test_embedded_factory_and_receipt_failure(self):
        body = Path(p.__file__).read_bytes()
        module = ModuleType("from_site")
        exec(compile(body,"<pack33>","exec"),vars(module))
        for fail in (False,True):
            calls=[]
            cfg=SimpleNamespace(model=object(),model_config=SimpleNamespace(model="pinned"),calls=calls)
            client=SimpleNamespace(vllm_config=cfg,drafter=SimpleNamespace(load_model=lambda:calls.append("draft")))
            def record(receipt):
                calls.append(receipt)
                if fail:
                    raise OSError("no space")
            wrapped = module.wrap_load_model(loader,record)
            with patch.object(module,"pack",return_value={"weights":252}) as mock:
                if fail:
                    with self.assertRaises(OSError):
                        wrapped(client)
                    self.assertFalse(hasattr(client,"model"))
                else:
                    self.assertEqual(wrapped(client),17)
                    self.assertIs(client.model,cfg.model)
                mock.assert_called_once_with(cfg.model,model_dir="pinned")
            self.assertEqual(calls,["native",{"weights":252}]+([] if fail else ["draft"]))
            self.assertIs(loader.__globals__["get_model"],get_model)


if __name__=="__main__":
    unittest.main()
