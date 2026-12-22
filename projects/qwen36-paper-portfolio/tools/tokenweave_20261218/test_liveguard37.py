"""CPU-only checks of the rendered score entry, coverage and strict audit."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import liveguard37 as guard
from workspace29 import LAYERS, QLENS

ERRORS=(ValueError,RuntimeError,AssertionError)
PROMPT=guard.parent.d.OBS.token_hash([22])


def site():
    m=ModuleType("mock_site")
    exec(guard.render(guard.split.f.render(PROMPT)),m.__dict__)
    return m


def fake():
    q=t.zeros(25,6,256,dtype=t.bfloat16)
    k=t.ones(2,128,256,dtype=q.dtype)
    return dict(query=q,key=k,value=k.clone(),atten_mask=t.ones(1,1,dtype=t.bool),
                block_table=t.ones(13,266,dtype=t.int32),num_heads=6,num_key_value_heads=1,
                scale=0.0625,input_layout="TND",sparse_mode=3,block_size=128,
                actual_seq_lengths=QLENS,actual_seq_lengths_kv=[33274]*12+[33279])


def layout():
    return [[PROMPT if i==11 else str(i),33272,2,1] for i in range(12)]+[["tail",33278,1,0]]


def record():
    return dict(layout="TND",page=128,q=QLENS,kv=[33274]*12+[33279],mode="NONE",
                capturing=False,draft=False,calls=[])


class Live(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)
        self.m=site()
        self.body=fake()
        self.npu=NS(current_stream=lambda:3,is_current_stream_capturing=lambda:False)
        p=patch.object(t,"npu",self.npu,create=True)
        p.start()
        self.addCleanup(p.stop)

    def test_device_choice_and_raw_receipt(self):
        m=self.m
        body=self.body
        rec=record()
        count=[]
        def score(**kw):
            for key,x in kw.items():
                self.assertIs(x,body[key])
            y=body["query"].clone()
            i=len(count)
            count.append(i)
            if i==0:
                y[23,1,1]=-0.0
            if i in (4,5):
                y[1,2,3]=float(i)
            return y,None
        for layer in LAYERS:
            out,aux=m._out_ws29(t,NS(npu_fused_infer_attention_score=score),body,layer,rec)
            self.assertFalse(out.view(t.int16).any())
            self.assertIsNone(aux)
        self.assertEqual(len(count),48)
        frame=dict(rows=layout(),guard37=m._collect37(t,rec))
        eligible,calls=guard.audit_frame(frame)
        self.assertTrue(eligible)
        self.assertEqual(len(calls),16)
        self.assertTrue(calls[0]["replaced"] and calls[0]["disagreed"])
        self.assertEqual(calls[0]["changed_slot11"],1)
        self.assertTrue(calls[1]["rejected"] and not calls[1]["replaced"])
        self.assertEqual(calls[1]["flags"],0)
        self.assertFalse(any(c["disagreed"] for c in calls[2:]))
        self.frame=frame

    def test_unexpected_or_forged_records_rejected(self):
        self.test_device_choice_and_raw_receipt()
        for change in (lambda r:r["guard37"]["calls"].pop(),
                       lambda r:r["guard37"]["calls"][0].update(flags=15),
                       lambda r:r["guard37"]["calls"][0]["diffs"][0].pop(),
                       lambda r:r["guard37"]["calls"][1].update(score_calls=1),
                       lambda r:r["guard37"].update(mode="FULL"),
                       lambda r:r["rows"][4].__setitem__(1,126)):
            x=deepcopy(self.frame)
            change(x)
            with self.assertRaises(ERRORS):
                guard.audit_frame(x)
        self.assertEqual(guard.audit_frame(dict(self.frame,guard37=None)),(True,None))

    def test_adapter_returned_to_real_model_interface_and_uninstalled(self):
        m=self.m
        m._before_ws29=lambda:None
        dispatch=[]
        q=self.body["query"]
        def score(**kw):
            i=len(dispatch)
            dispatch.append(i)
            y=q.clone()
            if i%3==0:
                y[22,4,0]=1
            return y,None
        tn=NS(npu_fused_infer_attention_score=score)
        glob=dict(payload=self.body,torch_npu=tn)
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
""",glob)
        cls,base=glob["Impl"],glob["DeviceOperator"]
        layers=[NS(self_attn=NS(attn=NS(impl=cls(i)))) for i in range(64)]
        ctx=NS(cudagraph_runtime_mode="NONE",capturing=False)
        backend=NS(__file__="b",DeviceOperator=base,AscendAttentionBackendImpl=cls,
                   envs_vllm=NS(VLLM_BATCH_INVARIANT=False),HardwareCapability=NS(CHUNKED_PREFILL_PHASE_SPLIT=0),
                   get_current_hardware_profile=lambda:NS(supports=lambda _:False),
                   _EXTRA_CTX=NS(capturing=False,is_draft_model=False))
        class Runner:
            def _model_forward(self):
                if ctx.cudagraph_runtime_mode!="NONE" or backend._EXTRA_CTX.is_draft_model:
                    return "bypass"
                for i in LAYERS:
                    dest=t.empty_like(q)
                    meta=NS(num_actual_tokens=25,num_prefills=0,causal=True)
                    r=layers[i].self_attn.attn.impl.forward_fused_infer_attention(
                        NS(device=NS(type="npu")),None,None,meta,dest)
                    if r is not dest or r.any():
                        raise ValueError("unverified score consumed")
                return "ok"
        modules={"vllm":NS(forward_context=NS(get_forward_context=lambda:ctx,__file__="ctx")),
                 "vllm_ascend.attention":NS(attention_v1=backend),
                 "vllm_ascend.device":NS(device_op=NS(__file__="d",torch_npu=tn,BaseDeviceAdaptor=base)),
                 "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=Runner)}
        runner=Runner()
        runner.model=NS(model=NS(layers=layers))
        runner.input_batch=NS(req_ids=list(range(13)),num_computed_tokens_cpu=[33272]*12+[33278],
                              num_prompt_tokens=[32768]*13)
        runner.query_start_loc=NS(np=[0]+QLENS)
        files={"b":m._BACKEND29,"d":m._DEVICE29,"ctx":m._CTX29}
        with patch.dict(sys.modules,modules),patch.dict("os.environ",{"Q38_OBSERVE":"fixture"}),\
             patch("importlib.metadata.version",lambda p:"2.10.0.post7" if p=="torch-npu" else "0.30.0"),\
             patch("tw_capture.sha",lambda p:files[p]), t.inference_mode():
            m.register()
            m.register()
            ctx.cudagraph_runtime_mode="FULL"
            self.assertEqual(runner._model_forward(),"bypass")
            ctx.cudagraph_runtime_mode="NONE"
            backend._EXTRA_CTX.is_draft_model=True
            self.assertEqual(runner._model_forward(),"bypass")
            backend._EXTRA_CTX.is_draft_model=False
            self.assertFalse(dispatch)
            self.assertEqual(runner._model_forward(),"ok")
            self.assertEqual(len(dispatch),48)
            hit=m._collect37(t,m._take_ws29())
            self.assertTrue(all(x["flags"]==12 for x in hit["calls"]))
            self.assertIsNone(m._take_ws29())
            with patch.object(tn,"npu_fused_infer_attention_score",side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError,"boom"):
                    runner._model_forward()
            self.assertTrue(all("forward_fused_infer_attention" not in vars(l.self_attn.attn.impl)
                                for l in layers))
            self.assertIs(backend.DeviceOperator,base)

    def test_all_ranks_and_target_position(self):
        self.test_device_choice_and_raw_receipt()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"Bobs"/"q38_observe"
            path.mkdir(parents=True)
            ctx=NS(arm="C",length=32768,prompts=[[n] for n in range(34)],prompt=PROMPT,
                   rendered={"tw_observe.py":"a"*64})
            pins={}
            for i in range(4):
                head=dict(rank=i,logical=i,physical=i+2,source="a"*64,length=32768,pid=i+1)
                frames=[dict(step=j,rank=i,rows=[],guard37=None) for j in range(1,824)]
                frames.append(dict(self.frame,step=824,rank=i))
                f=path/f"sample-{i}.jsonl"
                f.write_text("\n".join(map(json.dumps,[head,*frames])),encoding="utf-8")
                pins[f.name]=guard.digest(f)
            arm={"layout":[[]]*823+[layout()],"summary":{"trace_sha256":pins}}
            rows=[dict(position=i,step=824,slot=11,flat=22) for i in range(1,513)]
            res=guard.extract(ctx,Path(temp),arm,rows)
            self.assertTrue(res["complete"])
            self.assertEqual((res["layer_calls"],res["score_calls"]),(64,192))
            self.assertEqual((res["replacements"],res["rejections"]),(4,4))
            rows[505]["step"]=823
            self.assertFalse(guard.extract(ctx,Path(temp),arm,rows)["complete"])
            f.write_bytes(f.read_bytes()+b"\n")
            with self.assertRaises(ERRORS):
                guard.extract(ctx,Path(temp),arm,rows)

    def test_strict_gate_and_model_state(self):
        job=NS(side="C",role="Bobs",weave=True,packed=False)
        for passed,complete,n,rej,model,strict in (
                (True,True,0,0,True,True),(True,True,1,0,True,False),
                (True,True,1,1,False,False),(False,True,0,0,False,False),
                (True,False,0,0,False,False)):
            data=dict(ordered_exact=passed,extra={"probe":dict(complete=complete,rejections=rej,
                       nonfinite=0,raw_disagreements=n)})
            with patch.object(guard.split,"audit",return_value=data):
                v=guard.checked(job,None)
                self.assertEqual(v["candidate_ordered_exact"],model)
                self.assertEqual(v["ordered_exact"],strict)
                self.assertEqual(set(v["native_controls"]),{"R","R2"})


if __name__=="__main__":
    unittest.main()
