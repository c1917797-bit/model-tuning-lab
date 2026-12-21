"""Synthetic CPU controls, with no production prompts, devices or pages."""
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import focus26 as f
import test_order24 as fixture
import tw_capture
try:
    import torch
except ImportError:
    torch=None


def site():
    module=ModuleType("mock_site")
    exec(f.render("1"*64),module.__dict__)
    return module


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Focus(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.m=site()
        self.page=128
        n=(33247+127)//128
        self.n=n
        table=torch.arange(n-1,-1,-1,dtype=torch.int32)
        row=lambda i:int(table[i//128])*128+i%128
        self.slots=[row(33245),row(33246)]
        self.meta=NS(query_start_loc=torch.tensor(list(range(0,25,2))+[25]),
                     seq_lens=torch.tensor([33247]*13),
                     slot_mapping=torch.tensor([1]*22+self.slots+[0]),
                     block_tables=table.repeat(13,1))
        cache=torch.zeros(n,2,128,1,256,dtype=torch.bfloat16)
        cache[0,:,33247%128:]=float("nan")
        self.cache=cache[:,0],cache[:,1]

    def test_only_owned_logical_tokens(self):
        a=self.m._cache26(torch,self.cache,self.meta)
        altered=self.cache[0]
        altered[-2,5,0,9]=1
        b=self.m._cache26(torch,(altered.transpose(1,2),self.cache[1].transpose(1,2)),self.meta)
        self.assertEqual(a["v"],b["v"])
        c=f.difference(({},a,[]),({},b,[]))["cache"]["k"]
        self.assertEqual(c["changed_sections"],["prompt"])
        self.assertEqual(c["first_logical_interval"],[128,192])
        self.assertEqual(c["changed_64_blocks"],1)
        self.meta.slot_mapping[22]=0
        with self.assertRaisesRegex(RuntimeError,"physical writes"):
            self.m._cache26(torch,self.cache,self.meta)

    def test_scoped_projection_and_gate(self):
        class Weight:
            def __init__(self,width,height,ptr):
                self.shape=(width,height)
                self.ptr=ptr
            def data_ptr(self):
                return self.ptr
        aq,ao=Weight(3584,5120,1),Weight(5120,1536,2)
        attn=NS(layer_name="language_model.model.layers.19.self_attn.attn",impl=object())
        layers=[None]*64
        layers[19]=NS(self_attn=NS(o_proj=NS(weight=ao),qkv_proj=NS(weight=aq),attn=attn))
        report=dict(errors=[],projections=[])
        probe=self.m._Focus26(torch,NS(model=NS(model=NS(layers=layers))),report,"tp")
        def zeros(*shape):
            return torch.zeros(*shape,dtype=torch.bfloat16)
        def gemm(x,w,b):
            if w is aq:
                return zeros(25,3584)
            self.assertIs(w,ao)
            return zeros(25,5120)
        def split(qkv):
            return zeros(25,1536),zeros(25,256),zeros(25,256),zeros(25,1536)
        def backend(impl,layer,q,k,v,cache,meta,output=None):
            output.fill_(2.)
            return output
        def unified(q,k,v,out,layer_name,**kwargs):
            self.assertEqual(layer_name,attn.layer_name)
            probe.attention(backend,attn.impl,attn,q,k,v,self.cache,self.meta,output=out)
        api=NS(unquantized_gemm=gemm,all_reduce=lambda x,group:x,
               triton_split_qkv_rmsnorm_mrope=split,unified_attention_with_output=unified)
        def forward(x,o):
            y=torch.ops.vllm.unquantized_gemm(x,aq,None)
            q,k,v,g=torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(qkv=y)
            torch.ops.vllm.unified_attention_with_output(q.view(-1,6,256),k.view(-1,1,256),
                 v.view(-1,1,256),o,attn.layer_name,kv_cache_dummy_dep=None)
            z=torch.ops.vllm.unquantized_gemm(o.view(-1,1536)*torch.sigmoid(g),ao,None)
            return torch.ops.vllm.all_reduce(z,"tp")
        mock=torch
        local=f.private(forward,torch=tw_capture.View(mock,ops=NS(vllm=api)))
        worker=self.m._focus_copy26(local,probe)
        out=worker(zeros(25,5120),zeros(25,6,256))
        self.assertEqual(out.shape,(25,5120))
        probe.finish()
        summary,data=f.point(report)
        self.assertTrue(summary["complete"],summary)
        self.assertEqual(summary["gate_product_exact"],[True,True])
        self.assertEqual(summary["missing"],[])
        self.assertEqual(len(report["projections"]),1)
        other=deepcopy(data)
        other[0]["attn_out"][0]["heads"][4]="0"*64
        other[0]["attn_out"][0]["sha"]="0"*64
        self.assertEqual(f.difference(data,other)["target"],{"attn_out":[4]})
        del report["focus"]["stages"]["sigmoid_out"]
        self.assertFalse(f.point(report)[0]["complete"])


class Site(unittest.TestCase):
    def test_same_probe_on_both(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        f.t.s.configure(p,a,None,"test",self.deploy)
        p.prompt=f.t.OBS.token_hash(p.prompts[f.t.I])
        p.rendered["tw_observe.py"]=f.w.sha(f.w.render(p.prompt))
        with patch.object(f.t.n,"A1",a["summary"]["owner"]):
            ctx=f.t.v.vanilla(p,a)
        with patch.object(f.t.v,"setup",return_value=(ctx,a,p)):
            native,_,parent=f.setup(None,None)
        for obj,role in ((native,"Aobs"),(parent,"Bobs")):
            plan,_=f.expected(obj,Path("/plan")/role,role,1)
            self.assertEqual(plan["launcher_sha"],f.digest(f.__file__))
            self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],f.w.sha(f.render(p.prompt)))
            self.assertEqual("tw_live.py" in plan["plugin_hashes"],role=="Bobs")
            self.assertEqual(plan["natural_replay"]["layer"],19)


if __name__=="__main__":
    unittest.main()
