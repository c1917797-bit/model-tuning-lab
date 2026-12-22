"""Synthetic CPU and fake-ABI controls, no production requests or NPU."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import open28
import q32free27
import workspace29 as s
import witness29
try:
    import torch
except ImportError:
    torch=None

ERRORS=(ValueError,RuntimeError,AssertionError)


def site():
    m=ModuleType("mock_site")
    exec(s.render(q32free27.render("1"*64)),m.__dict__)
    return m


def fixture():
    h=s.d.OBS.token_hash([22])
    rows=[[h if i==11 else str(i),33272,2,1] for i in range(12)]+[["tail",33278,1,0]]
    calls=[dict(layer=i,private=True,workspace_bytes=i+100,same_stream=True,score_calls=1)
           for i in s.LAYERS]
    rec=dict(layout="TND",page=128,q=s.QLENS,kv=[33274]*12+[33279],mode="NONE",
             capturing=False,draft=False,calls=calls)
    return dict(rows=rows,workspace29=rec)


class Audit(unittest.TestCase):
    def test_scope_and_composition(self):
        for f in (q32free27,open28):
            body=f.render("1"*64)
            self.assertIn(b"_before_ws29=register",s.render(body))
            with self.assertRaises(ERRORS):
                s.render(witness29.render(body))
        m=site()
        runner=NS(input_batch=NS(req_ids=list(range(13)),num_computed_tokens_cpu=[33272]*13,
                                 num_prompt_tokens=[32768]*13),query_start_loc=NS(np=[0]+s.QLENS))
        self.assertEqual(m._elig_ws29(runner),[33272]*13)
        runner.input_batch.num_computed_tokens_cpu[11]=32767
        self.assertIsNone(m._elig_ws29(runner))
        runner.input_batch.num_computed_tokens_cpu[11]=33272
        runner.query_start_loc.np[-1]=26
        self.assertIsNone(m._elig_ws29(runner))

    def test_coverage(self):
        self.assertEqual(len(s.audit_frame(fixture())),16)
        for change in (lambda r:r.update(workspace29=None),
                       lambda r:r["workspace29"].update(capturing=True),
                       lambda r:r["workspace29"].update(mode="FULL"),
                       lambda r:r["workspace29"]["calls"].pop(),
                       lambda r:r["workspace29"]["calls"][1].update(score_calls=2),
                       lambda r:r["workspace29"]["calls"][0].update(workspace_bytes=0),
                       lambda r:r["workspace29"]["calls"][3].update(same_stream=False),
                       lambda r:r["rows"].pop()):
            frame=fixture()
            change(frame)
            with self.assertRaises(ERRORS):
                s.audit_frame(frame)

    def test_all_ranks(self):
        ctx=NS(prompt=s.d.OBS.token_hash([22]),prompts=[[i] for i in range(34)],
               arm="A",rendered={"tw_observe.py":"3"*64})
        rows=[None]*512
        rows[505]=dict(position=506,step=824,slot=11,flat=22)
        arm=dict(summary=dict(trace_sha256={}))
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/"Aobs"/"q38_observe"
            folder.mkdir(parents=True)
            for i in range(4):
                path=folder/f"sample-{i}.jsonl"
                hdr=dict(rank=i,logical=i,physical=i+2,source="3"*64)
                records=[dict(rows=[],workspace29=None,step=j,rank=i) for j in range(1,825)]
                records[-1].update(fixture())
                raw=b"\n".join(json.dumps(x).encode() for x in [hdr,*records])
                path.write_bytes(raw)
                arm["summary"]["trace_sha256"][path.name]=s.w.sha(raw)
            out=s.extract(ctx,Path(name),arm,rows)
            self.assertEqual(out["steps"],[824])
            self.assertEqual(out["score_calls"],64)
            self.assertEqual(out["ranks"][0]["ws_bytes"],[103,163])
            path.write_bytes(raw+b"\n")
            with self.assertRaises(ERRORS):
                s.extract(ctx,Path(name),arm,rows)


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Dispatch(unittest.TestCase):
    def test_original_adapter_single_score_and_restore(self):
        m=site()
        m._before_ws29=lambda:None
        calls=[]
        shape=(25,6,256)
        q=torch.zeros(shape,dtype=torch.bfloat16)
        k=torch.ones(5,128,256,dtype=q.dtype)
        v=k.clone()
        ws=torch.empty(2051,dtype=torch.uint8)
        bad=[False]
        def size(**kw):
            calls.append("size")
            self.assertIs(kw["query"],q)
            self.assertIs(kw["value"],v)
            return ws
        def out(**kw):
            calls.append("out")
            self.assertIs(kw["workspace"],ws)
            self.assertIs(kw["key"],k)
            if bad[0]:
                raise RuntimeError("native error")
            kw["out"][0].fill_(4)
            return tuple(kw["out"])
        tn=NS(npu_fused_infer_attention_score=NS(out=out),
              _npu_fused_infer_attention_score_get_max_workspace=size)
        kw=dict(query=q,key=k,value=v,atten_mask=torch.ones(1,1,dtype=torch.bool),
                block_table=torch.ones(13,300,dtype=torch.int32),num_heads=6,num_key_value_heads=1,
                scale=0.0625,input_layout="TND",sparse_mode=3,block_size=128,
                actual_seq_lengths=s.QLENS,actual_seq_lengths_kv=[33274]*12+[33279])
        g=dict(torch_npu=tn,payload=kw)
        exec("""
class DeviceOperator:
    @classmethod
    def npu_fused_infer_attention_score(cls,**kw):
        return torch_npu.npu_fused_infer_attention_score(**kw)
class Impl:
    sinks=sliding_window=kv_sharing_target_layer_name=None
    enable_c8_quant=pcp_enabled=False
    def __init__(self,i):
        self._layer_name='language_model.model.layers.%d.self_attn.attn'%i
    def forward_fused_infer_attention(self,query,key,value,attn_metadata,output,kv_cache=None):
        output.copy_(DeviceOperator.npu_fused_infer_attention_score(**payload)[0])
        return output
""",g)
        impl=g["Impl"]
        base=g["DeviceOperator"]
        layers=[NS(self_attn=NS(attn=NS(impl=impl(i)))) for i in range(64)]
        meta=NS(num_actual_tokens=25,num_prefills=0,causal=True)
        ctx=NS(cudagraph_runtime_mode="NONE",capturing=False)
        backend=NS(__file__="b",DeviceOperator=base,AscendAttentionBackendImpl=impl,
                   envs_vllm=NS(VLLM_BATCH_INVARIANT=False),HardwareCapability=NS(CHUNKED_PREFILL_PHASE_SPLIT=0),
                   get_current_hardware_profile=lambda:NS(supports=lambda _:False),
                   _EXTRA_CTX=NS(capturing=False,is_draft_model=False))
        class Runner:
            def _model_forward(self):
                if ctx.capturing or backend._EXTRA_CTX.is_draft_model:
                    return "bypass"
                for i in s.LAYERS:
                    x=torch.empty_like(q)
                    r=layers[i].self_attn.attn.impl.forward_fused_infer_attention(
                        NS(device=NS(type="npu")),None,None,meta,x)
                    if r is not x or x[0,0,0].item()!=4:
                        raise ValueError("out")
                return "result"
        modules={"vllm":NS(forward_context=NS(get_forward_context=lambda:ctx,__file__="ctx")),
                 "vllm_ascend.attention":NS(attention_v1=backend),
                 "vllm_ascend.device":NS(device_op=NS(__file__="d",torch_npu=tn,BaseDeviceAdaptor=base)),
                 "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=Runner)}
        runner=Runner()
        runner.model=NS(model=NS(layers=layers))
        runner.input_batch=NS(req_ids=list(range(13)),num_computed_tokens_cpu=[33272]*12+[33278],
                              num_prompt_tokens=[32768]*13)
        runner.query_start_loc=NS(np=[0]+s.QLENS)
        files={"b":m._BACKEND29,"d":m._DEVICE29,"ctx":m._CTX29}
        with patch.dict(sys.modules,modules),patch.dict("os.environ",{"Q38_OBSERVE":"fixture"}),\
             patch("importlib.metadata.version",lambda p:"2.10.0.post7" if p=="torch-npu" else "0.30.0"),\
             patch("tw_capture.sha",lambda p:files[p]),patch.object(torch,"npu",NS(
                 is_current_stream_capturing=lambda:False,current_stream=lambda:3),create=True):
            m.register()
            m.register()
            ctx.capturing=True
            self.assertEqual(runner._model_forward(),"bypass")
            ctx.capturing=False
            backend._EXTRA_CTX.is_draft_model=True
            self.assertEqual(runner._model_forward(),"bypass")
            backend._EXTRA_CTX.is_draft_model=False
            self.assertEqual(runner._model_forward(),"result")
            self.assertEqual(calls,["size","out"]*16)
            self.assertEqual(s.audit_frame(dict(fixture(),workspace29=m._take_ws29())),[2051]*16)
            self.assertIsNone(m._take_ws29())
            bad[0]=True
            with self.assertRaisesRegex(RuntimeError,"native error"):
                runner._model_forward()
            self.assertEqual(calls,["size","out"]*17)
            self.assertIsNone(m._take_ws29())
            self.assertIs(backend.DeviceOperator,base)
            self.assertIs(g["torch_npu"],tn)
            self.assertTrue(all("forward_fused_infer_attention" not in vars(l.self_attn.attn.impl)
                                for l in layers))


if __name__=="__main__":
    unittest.main()
