"""CPU-only exercise of the rendered Q32 observer, adapter and audit."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import lse52 as hook
import q32free27 as q

PROMPT = q.OBS.token_hash([22])
ERRORS = (ValueError,RuntimeError,AssertionError)


def site():
    module = ModuleType("test_observer")
    exec(hook.render(q.render(PROMPT)),module.__dict__)
    return module


def layout(start):
    return [[PROMPT if i==11 else str(i),start,2,1] for i in range(12)]+[["tail",33278,1,0]]


def envelope(rows):
    return dict(layout="TND",page=128,q=hook.QLENS,kv=[v+n for _,v,n,_ in rows],
                mode="NONE",capturing=False,draft=False,calls=[])


class Candidate(unittest.TestCase):
    def setUp(self):
        self.addCleanup(t.set_num_threads,t.get_num_threads())
        t.set_num_threads(1)
        self.m = site()
        self.rows = layout(33261)
        self.record = envelope(self.rows)
        self.query = t.arange(25).to(t.bfloat16)[:,None,None].expand(25,6,256).contiguous()
        self.body = dict(query=self.query,key=t.ones(2,128,256,dtype=t.bfloat16),
                         value=t.ones(2,128,256,dtype=t.bfloat16),
                         block_table=t.ones(13,260,dtype=t.int32),atten_mask=t.ones(2,2,dtype=t.bool),
                         input_layout="TND",sparse_mode=3,block_size=128,num_heads=6,
                         num_key_value_heads=1,scale=0.0625,actual_seq_lengths=hook.QLENS,
                         actual_seq_lengths_kv=self.record["kv"])
        self.outputs = []
        self.tn = NS(npu_fused_infer_attention_score=self.score)
        self.npu = NS(current_stream=lambda:3,is_current_stream_capturing=lambda:False)
        p = patch.object(t,"npu",self.npu,create=True)
        p.start()
        self.addCleanup(p.stop)

    def score(self,**kw):
        self.assertIs(kw.pop("softmax_lse_flag"),True)
        self.assertEqual(self.body.keys(),kw.keys())
        for name,value in kw.items():
            self.assertIs(value,self.body[name])
        y = kw["query"].clone()
        y[22,4,0] = -0.0
        out = (y,t.ones(25,6,1))
        self.outputs.append(out)
        return out

    def test_exact_score_object_and_unused_lse(self):
        for layer in hook.LAYERS:
            y,aux = self.m._out_ws29(t,self.tn,self.body,layer,self.record)
            self.assertIs(y,self.outputs[-1][0])
            self.assertTrue(t.signbit(y[22,4,0]))
            self.assertIsNone(aux)
        self.assertEqual(len(self.outputs),16)
        self.assertNotIn("softmax_lse_flag",self.body)
        self.assertIsNone(self.m._collect52(t,None))
        self.outputs[-1][1][22,4,0]=float("nan")
        rec = self.m._collect52(t,self.record)
        frame = dict(rows=self.rows,lse52=rec)
        ok,calls = hook.audit_frame(json.loads(json.dumps(frame,allow_nan=False)))
        self.assertTrue(ok)
        self.assertEqual(len(calls),16)
        self.assertFalse(calls[-1]["lse_finite"])
        self.assertTrue(all(c["score_finite"] for c in calls))
        for mutate in (lambda x:x["rows"][12].__setitem__(1,32767),
                       lambda x:x["rows"][6].__setitem__(3,0),
                       lambda x:x["lse52"]["calls"].pop(),
                       lambda x:x["lse52"].update(mode="FULL"),
                       lambda x:x["lse52"]["calls"][2].update(score_calls=2),
                       lambda x:x["lse52"]["calls"][3].update(softmax_lse_flag=False),
                       lambda x:x["lse52"]["calls"][6].update(lse_shape=[1])):
            altered = deepcopy(frame)
            mutate(altered)
            with self.assertRaises(ERRORS):
                hook.audit_frame(altered)

    def test_bad_abi_has_no_retry_or_fallback(self):
        for aux in (None,t.empty(1),t.empty(25,6),t.empty(25,6,1,dtype=t.bfloat16)):
            with patch.object(self.tn,"npu_fused_infer_attention_score",
                              return_value=(self.query.clone(),aux)) as op:
                with self.assertRaises(ERRORS):
                    self.m._out_ws29(t,self.tn,self.body,3,self.record)
                self.assertEqual(op.call_count,1)
        with patch.object(self.tn,"npu_fused_infer_attention_score",
                          return_value=(self.query,t.empty(25,6,1))) as op:
            with self.assertRaises(ERRORS):
                self.m._out_ws29(t,self.tn,self.body,3,self.record)
            self.assertEqual(op.call_count,1)
        self.assertFalse(self.record["calls"])
        with self.assertRaises(ERRORS):
            self.m._out_ws29(t,self.tn,dict(self.body,softmax_lse_flag=False),3,self.record)
        self.assertFalse(self.outputs)

    def test_rendered_worker_adapter_scope_and_restore(self):
        m=self.m
        m._before_ws29=lambda:None
        g=dict(torch_npu=self.tn,payload=self.body)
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
        y,aux=DeviceOperator.npu_fused_infer_attention_score(**payload)
        assert aux is None
        output.copy_(y)
        return output
""",g)
        impl,base=g["Impl"],g["DeviceOperator"]
        layers=[NS(self_attn=NS(attn=NS(impl=impl(i)))) for i in range(64)]
        ctx=NS(cudagraph_runtime_mode="NONE",capturing=False)
        backend=NS(__file__="b",DeviceOperator=base,AscendAttentionBackendImpl=impl,
                   envs_vllm=NS(VLLM_BATCH_INVARIANT=False),HardwareCapability=NS(CHUNKED_PREFILL_PHASE_SPLIT=0),
                   get_current_hardware_profile=lambda:NS(supports=lambda _:False),
                   _EXTRA_CTX=NS(capturing=False,is_draft_model=False))
        case=self
        class Runner:
            def _model_forward(self):
                modified=[i for i,l in enumerate(layers)
                          if "forward_fused_infer_attention" in vars(l.self_attn.attn.impl)]
                if not modified:
                    return "native"
                case.assertEqual(modified,hook.LAYERS)
                for i in modified:
                    dest=t.empty_like(case.query)
                    r=layers[i].self_attn.attn.impl.forward_fused_infer_attention(
                        NS(device=NS(type="npu")),None,None,
                        NS(num_actual_tokens=25,num_prefills=0,causal=True),dest)
                    case.assertIs(r,dest)
                    case.assertTrue(t.equal(r.view(t.int16),case.outputs[-1][0].view(t.int16)))
                return "hit"
        modules={"vllm":NS(forward_context=NS(get_forward_context=lambda:ctx,__file__="ctx")),
                 "vllm_ascend.attention":NS(attention_v1=backend),
                 "vllm_ascend.device":NS(device_op=NS(__file__="d",torch_npu=self.tn,BaseDeviceAdaptor=base)),
                 "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=Runner)}
        runner=Runner()
        runner.model=NS(model=NS(layers=layers))
        b=runner.input_batch=NS(req_ids=list(range(13)),num_computed_tokens_cpu=[33261]*12+[33278],
                                num_prompt_tokens=[32768]*13)
        runner.query_start_loc=NS(np=[0]+hook.QLENS)
        spec=NS(method="mtp",num_speculative_tokens=1)
        runner.vllm_config=NS(speculative_config=spec)
        files={"b":m._BACKEND29,"d":m._DEVICE29,"ctx":m._CTX29}
        with patch.dict(sys.modules,modules),patch.dict("os.environ",{"Q38_OBSERVE":"fixture"}),\
             patch("importlib.metadata.version",lambda p:"2.10.0.post7" if p=="torch-npu" else "0.30.0"),\
             patch("tw_capture.sha",lambda p:files[p]), t.inference_mode():
            m.register()
            m.register()
            for obj,k,v in ((ctx,"cudagraph_runtime_mode","FULL"),(ctx,"capturing",True),
                            (backend._EXTRA_CTX,"is_draft_model",True),(backend._EXTRA_CTX,"capturing",True),
                            (self.npu,"is_current_stream_capturing",lambda:True),
                            (b,"num_computed_tokens_cpu",[32767]*13),(b,"req_ids",[0]*12),
                            (b,"num_prompt_tokens",[65536]*13),(spec,"method","eagle3"),
                            (spec,"num_speculative_tokens",2),
                            (runner.query_start_loc,"np",[0]+hook.QLENS[:-2]+[23,25])):
                with patch.object(obj,k,v):
                    self.assertEqual(runner._model_forward(),"native")
                    self.assertIsNone(m._take_ws29())
            self.assertFalse(self.outputs)
            for name in ("mtp","qwen3_5_mtp"):
                spec.method=name
                self.assertEqual(runner._model_forward(),"hit")
                hit=m._collect52(t,m._take_ws29())
                self.assertEqual(len(hit["calls"]),16)
                self.assertIsNone(m._take_ws29())
            self.assertEqual(len(self.outputs),32)
            with patch.object(self.tn,"npu_fused_infer_attention_score",side_effect=RuntimeError("boom")) as op:
                with self.assertRaisesRegex(RuntimeError,"boom"):
                    runner._model_forward()
                self.assertEqual(op.call_count,1)
            self.assertTrue(all("forward_fused_infer_attention" not in vars(l.self_attn.attn.impl)
                                for l in layers))
            self.assertIs(backend.DeviceOperator,base)
            self.assertIsNone(m._take_ws29())

    def test_four_rank_extraction_and_missing_hit(self):
        for layer in hook.LAYERS:
            self.m._out_ws29(t,self.tn,self.body,layer,self.record)
        hit=self.m._collect52(t,self.record)
        ctx=NS(prompt=PROMPT,prompts=[[i] for i in range(34)],length=32768,arm="C",
               rendered={"tw_observe.py":q.sha(hook.render(q.render(PROMPT)))})
        arm=dict(layout=[self.rows,[[PROMPT,33272,2,1]]],summary=dict(trace_sha256={}))
        rows=[dict(position=i,step=2,slot=0,flat=0) for i in range(1,513)]
        rows[494].update(step=1,slot=11,flat=22)
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/"Bobs"/"q38_observe"
            folder.mkdir(parents=True)
            def save(rank,rec):
                path=folder/f"sample-{rank}.jsonl"
                head=dict(rank=rank,logical=rank,physical=rank+2,pid=11+rank,
                          source=ctx.rendered["tw_observe.py"],length=32768)
                frames=[dict(step=i,rank=rank,rows=rr,results=None if rank else [],
                             trace26=None,witness26=None,lse52=rec if i==1 else None)
                        for i,rr in enumerate(arm["layout"],1)]
                raw=b"\n".join(json.dumps(x).encode() for x in [head,*frames])
                path.write_bytes(raw)
                arm["summary"]["trace_sha256"][path.name]=q.sha(raw)
                return path
            for rank in range(4):
                save(rank,hit)
            _,_,pins=q.OBS.trace(folder,32768,ctx.rendered["tw_observe.py"])
            self.assertEqual(pins,arm["summary"]["trace_sha256"])
            def review():
                return hook.extract(ctx,Path(name),arm,rows)
            proof=review()
            self.assertTrue(proof["complete"] and proof["focus"]["495"]["slot11_primary"])
            self.assertFalse(proof["focus"]["506"]["covered"] or proof["formal"]
                             or proof["numerical_gate_passed"] or proof["fix_proven"])
            self.assertEqual(proof["score_calls"],64)
            save(2,None)
            self.assertFalse(review()["complete"])
            damaged=deepcopy(hit)
            damaged["calls"][0]["score_finite"]=False
            p=save(2,damaged)
            self.assertFalse(review()["complete"])
            self.assertEqual(review()["nonfinite"][0]["rank"],2)
            p.write_bytes(p.read_bytes()+b"\n")
            with self.assertRaises(ERRORS):
                review()


if __name__=="__main__":
    unittest.main()
