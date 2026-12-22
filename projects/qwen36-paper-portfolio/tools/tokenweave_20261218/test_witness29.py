"""CPU-only synthetic controls for the read-only step 824 probe."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import open28
import q32free27
import tw_capture
import witness29 as s
try:
    import torch
except ImportError:
    torch=None


def site(renderer=q32free27.render):
    module=ModuleType("mock_site")
    exec(s.render(renderer("1"*64)),module.__dict__)
    return module


def report(tokens,positions):
    def pair():
        return ["a"*64,"b"*64]
    return dict(errors=[],context=dict(mode="NONE",capturing=False,descriptor=None),
                stream_capture=False,device=dict(tokens=tokens,positions=[positions]*3),
                lengths=s.LENGTHS,width=13,padded=32,input_shape=[32],position_shape=[3,32],
                wrapper=[],fx_functions=16,score_calls=[
                    dict(layer=i,query=pair(),score=pair()) for i in s.LAYERS],
                projections=[dict(layer=i,height=32,kind="o",input=pair(),local=pair(),after=pair())
                             for i in s.LAYERS])


class Audit(unittest.TestCase):
    def test_render(self):
        for f in (q32free27.render,open28.render):
            mod=site(f)
            self.assertFalse(hasattr(mod,"_fia_controls26"))
            mod._dispatch26={"n":1}
            self.assertIsNone(mod._take26(823))
            self.assertEqual(mod._take26(824),{"n":1})
            self.assertIsNone(mod._take26(824))

    def test_incomplete(self):
        x,y=["1"*64]*25,["2"*64]*25
        self.assertTrue(s.verify(report(x,y),x,y)["complete"])
        for change in (lambda r:r["projections"].pop(),
                       lambda r:r["score_calls"][0]["score"].pop(),
                       lambda r:r["score_calls"][0].update(layer=7),
                       lambda r:r["context"].update(mode="FULL"),
                       lambda r:r["device"].update(tokens=y),
                       lambda r:r.update(stream_capture=True)):
            r=report(x,y)
            change(r)
            self.assertFalse(s.verify(r,x,y)["complete"])
        self.assertFalse(s.verify(None,x,y)["complete"])

    def test_extract_and_drift(self):
        h=s.d.OBS.token_hash
        prompts=[[i] for i in range(34)]
        ctx=NS(arm="A",prompts=prompts,prompt=h([22]))
        arm=dict(rows=[dict(ids=[i]*512) for i in range(34)],summary=dict(trace_sha256={}))
        order=list(range(11))+[22,12]
        frame=dict(rows=[[h([i]),a,n,n-1] for i,a,n in zip(order,s.STARTS,s.LENGTHS)],
                   results=[[n,True,None,None,h([i]) if n==2 else None]
                            for i,n in zip(order,s.LENGTHS)],trace26=dict(previous=505))
        expected=s.d.device_expected(frame,{h(p):i for i,p in enumerate(prompts)},arm["rows"])
        rows=[None]*512
        rows[505:507]=[dict(position=506+i,step=824,slot=11,flat=22+i,
                            hidden=h([1]),logits=h([2]),choice=h([3])) for i in range(2)]
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/"Aobs"/"q38_observe"
            folder.mkdir(parents=True)
            for rank in range(4):
                path=folder/f"sample-{rank}.jsonl"
                records=[dict(rank=rank,step=i,rows=[],results=[],witness29=None)
                         for i in range(1,825)]
                records[-1].update(frame,witness29=report(*expected))
                raw=b"{}\n"+b"\n".join(json.dumps(x).encode() for x in records)
                path.write_bytes(raw)
                arm["summary"]["trace_sha256"][path.name]=s.w.sha(raw)
            a=s.extract(ctx,Path(name),arm,rows)
        b=deepcopy(a)
        self.assertTrue(s.compare(a,b)["all_observed_equal"])
        b["ranks"][3]["layers"][13]["score"][1]="c"*64
        b["ranks"][1]["layers"][14]["input"][0]="d"*64
        result=s.compare(a,b)
        self.assertEqual(result["first_observed_boundary"],
                         dict(layer=55,stage="score",flat=23,ranks=[3]))
        self.assertEqual(result["first_by_row"][0]["layer"],59)
        b["inputs_sha256"]="0"*64
        self.assertFalse(s.compare(a,b)["comparable"])


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Hooks(unittest.TestCase):
    def test_single_forward_and_restore(self):
        torch.set_num_threads(1)
        m=site()
        calls=[]
        q=torch.zeros(25,6,256,dtype=torch.bfloat16)
        y=q.clone()
        y[22,0,0]=4
        def score(**kwargs):
            calls.append("score")
            return y,None
        tn=NS(npu_fused_infer_attention_score=score)
        device=NS(torch_npu=tn,__file__="d")
        class Impl:
            def __init__(self,i):
                self._layer_name=f"language_model.model.layers.{i}.self_attn.attn"
            def forward_fused_infer_attention(self,**kw):
                return device.torch_npu.npu_fused_infer_attention_score(**kw)
        original=Impl.forward_fused_infer_attention
        att=NS(AscendAttentionBackendImpl=Impl,__file__="a")
        modules={"tw_capture":NS(sha=lambda f:{"d":m._DEVICE26,"a":m._ATTENTION26}[f],
                                 View=tw_capture.View),
                 "vllm_ascend.attention":NS(attention_v1=att),
                 "vllm_ascend.device":NS(device_op=device)}
        layers=[NS(self_attn=NS(attn=NS(impl=Impl(i)),o_proj=NS(weight=NS(
            shape=(5120,1536),data_ptr=lambda i=i:i)))) for i in range(64)]
        runner=NS(model=NS(model=NS(layers=layers)))
        r=dict(errors=[])
        probe=m._Projections26(torch,runner,r,"tp")
        self.assertEqual(list(probe.mapping),s.LAYERS)
        m._prior_fx26=lambda *args:probe
        with patch.dict(sys.modules,modules),patch.object(torch,"npu",NS(
                is_current_stream_capturing=lambda:False),create=True),m._Exit26() as stack:
            f=m._attach_fx26(stack,r,m._thread26(),torch,runner)
            layer=layers[3].self_attn
            result=layer.attn.impl.forward_fused_infer_attention(
                input_layout="TND",num_heads=6,num_key_value_heads=1,sparse_mode=3,query=q,
                actual_seq_lengths=list(range(2,25,2))+[25],actual_seq_lengths_kv=m._KV29)
            self.assertIs(result[0],y)
            self.assertIs(device.torch_npu,tn)
            z=torch.zeros(32,5120,dtype=torch.bfloat16)
            x=torch.zeros(32,1536,dtype=torch.bfloat16)
            x[:25]=y.reshape(25,-1)
            def gemm(*args):
                calls.append("gemm")
                return z
            def reduce(v,group):
                calls.append("reduce")
                v[23,0]=4
                return v
            self.assertIs(probe.gemm(gemm,x,layer.o_proj.weight),z)
            self.assertIs(probe.reduce(reduce,z,"tp"),z)
            x.zero_()
            y.zero_()
        f.finish()
        self.assertIs(Impl.forward_fused_infer_attention,original)
        self.assertEqual(calls,["score","gemm","reduce"])
        self.assertEqual(r["errors"],[])
        score,proj=r["score_calls"][0],r["projections"][0]
        self.assertEqual(score["score"],proj["input"])
        self.assertNotEqual(score["score"][0],score["query"][0])
        self.assertEqual(score["score"][1],score["query"][1])
        self.assertEqual(proj["local"][0],proj["after"][0])
        self.assertNotEqual(proj["local"][1],proj["after"][1])


if __name__=="__main__":
    unittest.main()
