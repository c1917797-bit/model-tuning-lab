"""CPU contract tests for the rendered S127 worker. No model or NPU claim."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch as t
import route127 as r
from test_attach126 import Memory, View, CTX
from test_fia82 import Clock


def rendered():
    blob=b"def dummy():\n"+r.a.observe97.ANCHOR+b"\n"
    env=dict(_os41=os,_json41=json,_sha41=sha256,_need41=r.need)
    with patch.object(r.a.observe97,"PARENT",sha256(blob).hexdigest()):
        exec(r.render(blob),env)
    return env


_ADAPTER="""
class Device:
    @staticmethod
    def npu_fused_infer_attention_score(**kw):
        return torch_npu.npu_fused_infer_attention_score(**kw)

DeviceOperator=Device
class Impl:
    sinks=sliding_window=kv_sharing_target_layer_name=None
    enable_c8_quant=pcp_enabled=False
    def __init__(self,index):
        self._layer_name="language_model.model.layers.%d.self_attn.attn"%index
    def forward_fused_infer_attention(self,query,key,value,attn_metadata,output,kv_cache=None):
        answer=DeviceOperator.npu_fused_infer_attention_score(**output)
        return answer[0]
"""


class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads,old)

    def setUp(self):
        self.env=rendered()
        self.logs=Memory()
        self.calls=[]
        self.received=[]
        self.fail=False
        self.skip=None
        self.ctrl=False
        self.native=[]
        self.clock=Clock()
        self.clock.current_device=lambda:0
        self.clock.is_current_stream_capturing=lambda:False
        def v1(**kw):
            self.native.append(kw)
            return t.zeros_like(kw["query"]),None
        def v2(**kw):
            self.calls.append(kw)
            if self.fail:
                raise RuntimeError("v2 failed")
            score=kw["query"].clone()
            score[-1,0,1]=-0.0
            self.received.append(score)
            return score,t.ones(len(score),6,1)
        self.tn=NS(npu_fused_infer_attention_score=v1,npu_fused_infer_attention_score_v2=v2,
                   __version__="2.10.0.post7")
        module=dict(torch_npu=self.tn)
        exec(_ADAPTER,module)
        dev=module["Device"]
        backend=NS(_EXTRA_CTX=NS(capturing=False,is_draft_model=False),DeviceOperator=dev,
                   AscendAttentionBackendImpl=module["Impl"])
        self.layers=[NS(self_attn=NS(attn=NS(impl=module["Impl"](i)))) for i in range(64)]
        self.worker=NS(model=NS(model=NS(layers=self.layers)),
                       speculative_config=NS(num_speculative_tokens=1,method="mtp"))
        modules={"tw_capture":NS(View=View,physical=lambda r:r+2),
                 "vllm_ascend.attention":NS(attention_v1=backend),
                 "vllm_ascend.device":NS(device_op=NS(BaseDeviceAdaptor=dev,torch_npu=self.tn))}
        for edit in (patch.dict(sys.modules,modules),patch.object(t,"npu",self.clock,create=True),
                     patch.object(t.distributed,"get_rank",return_value=0),
                     patch.object(t.distributed,"get_world_size",return_value=4)):
            edit.start()
            self.addCleanup(edit.stop)
        self.env["_joint126"]=lambda *args:args[-1]()
        self.data(3)

    def data(self,n):
        self.rows=[["req%d"%i,32810+i,2 if i<n-1 else 1] for i in range(n)]
        kv=t.zeros(266,2,128,256,dtype=t.bfloat16)
        self.body=dict(query=t.zeros(2*n-1,6,256,dtype=t.bfloat16),key=kv[:,0],value=kv[:,1],
                       input_layout="TND",num_heads=6,num_key_value_heads=1,sparse_mode=3,scale=0.0625,
                       block_size=128,block_table=t.arange(266,dtype=t.int32).repeat(n,1),
                       atten_mask=t.ones(2048,2048,dtype=t.bool),
                       actual_seq_lengths=list(range(2,2*n,2))+[2*n-1],
                       actual_seq_lengths_kv=[p+w for _,p,w in self.rows])

    def forward(self):
        meta=NS(num_actual_tokens=len(self.body["query"]),causal=True,num_prefills=0)
        q=NS(device=NS(type="npu",index=0))
        for i in range(3,64,4):
            if self.skip==i:
                continue
            fn=self.layers[i].self_attn.attn.impl.forward_fused_infer_attention
            returned=fn(q,None,None,meta,self.body)
            self.assertIs(returned,self.received[-1])
        return "primary"

    def run_step(self,step=31,rows=None,ctx=CTX,fn=None):
        return self.env["_route127"](t,self.worker,self.logs,step,self.rows if rows is None else rows,
                                      ctx,[32768]*32,fn or self.forward)

    def restored(self):
        self.assertFalse(any("forward_fused_infer_attention" in vars(layer.self_attn.attn.impl)
                             for layer in self.layers))

    def test_dynamic_ragged_no_reference_read(self):
        for step,n in ((31,3),(121,13),(822,4),(824,13),(876,2)):
            self.data(n)
            self.assertEqual(self.run_step(step),"primary")
            self.restored()
            self.assertFalse(self.native)
            record=self.logs.logs["route127-r0.jsonl"][-1]
            self.assertTrue(record["active"])
            self.assertEqual(record["count"],16)
            self.assertEqual([x["layer"] for x in record["calls"]],list(range(3,64,4)))
            for body in self.calls[-16:]:
                self.assertIs(body["return_softmax_lse"],True)
                for k in self.env["_FIELDS69"]:
                    self.assertIs(body[k],self.body[k])
                self.assertIs(body["actual_seq_qlen"],self.body["actual_seq_lengths"])
                self.assertIs(body["actual_seq_kvlen"],self.body["actual_seq_lengths_kv"])
            self.assertEqual(record["calls"][0]["lse"]["numel"],(2*n-1)*6)
        self.assertEqual(len(self.received),80)

    def test_other_batches_and_graph_bypass(self):
        ctrl=[]
        for rows,ctx in ((self.rows[:-1],CTX),(self.rows[::-1],CTX),(self.rows[-1:],CTX),
                         ([["a",0,2],["b",32800,1]],CTX),
                         (self.rows,NS(cudagraph_runtime_mode=NS(name="FULL"))),
                         (self.rows,NS(cudagraph_runtime_mode=NS(name="NONE"),capturing=True))):
            self.run_step(rows=rows,ctx=ctx,fn=lambda:ctrl.append(1))
        self.assertEqual(len(ctrl),6)
        self.assertFalse(self.calls)
        self.assertTrue(all(not row["active"] and not row["count"] for row in
                            self.logs.logs["route127-r0.jsonl"]))

    def test_no_retry_or_adapter_leak(self):
        self.fail=True
        with self.assertRaisesRegex(RuntimeError,"v2 failed"):
            self.run_step()
        self.restored()
        self.assertFalse(self.native)
        self.assertEqual(len(self.calls),1)
        self.fail=False
        self.skip=63
        with self.assertRaisesRegex(ValueError,"layer coverage"):
            self.run_step()
        self.restored()
        self.assertFalse(self.logs.logs)

    def test_native_replays_independent_of_active_and_shadow(self):
        self.data(13)
        env=self.env
        env["_kv69"]=lambda *args:dict(history="a"*64,target="b"*64,draft=None)
        probe=NS(fia={},blocks={i:{} for i in (3,11,15)})
        def save(i,name,x):
            probe.blocks[i][name]=x.detach().clone()
        probe.save=save
        calls=[]
        for i in range(3,64,4):
            score,lse=env["_score127"](t,self.tn,self.body,i,self.rows,calls,probe)
            self.assertIsNone(lse)
            self.assertIs(score,self.received[-1])
        self.assertFalse(self.native)
        self.assertEqual(list(probe.fia),[3,11,15])
        for i in (3,11,15):
            self.assertIs(probe.fia[i][0],self.tn.npu_fused_infer_attention_score)
            d=env["_detail109"](t,probe,i,self.rows,False)
            self.assertEqual([k["score"] for k in d["replay"]],[[],[24],[24]])
            self.assertEqual(d["native127"][0],d["native127"][1])
            self.assertEqual(d["snap"]["score"],env["_records127"](t,calls)[i//4]["score"])
        self.assertEqual(len(self.native),6)
        self.assertEqual(len(self.calls),16)

    def test_audit_coverage_and_tamper(self):
        self.data(13)
        self.run_step(step=824)
        on=self.logs.logs["route127-r0.jsonl"][0]
        on["step"]=822
        rows=[["x",32769,2]]
        off=dict(on,active=False,count=0,calls=[],widths=[2],
                 layout=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest())
        frames=[dict(off,step=i) for i in range(1,822)]+[on]
        header=dict(rank=0,pid=on["pid"],length=32768,physical=2,candidate=True)
        cache=[header]+[dict(mode=x["mode"],layout=x["layout"],step=x["step"]) for x in frames]
        samples=[header]+[dict(rows=rows)]*821+[dict(rows=[row+[1] for row in self.rows])]
        chain=dict(rank=0,pid=on["pid"],layout=on["layout"],step=822,ready=True,kind="chain",calls=[])
        for i in (3,11,15):
            d=on["calls"][i//4]
            chain["calls"].append(dict(layer=i,snap=dict(score=d["score"]),active127=deepcopy(d),
                                        replay=[dict(score=[])]*3,native127=[d["score"]]*2))
        def lines(p):
            return "a"*64,dict(route127=frames,rank=cache,sample=samples,chain109=[chain])[p.stem.split("-")[0]]
        with patch.object(r,"lines",side_effect=lines),patch.object(r.a.shadow126,"layer"):
            info=r.check(Path("sample"),0)
            self.assertEqual((info["calls"],info["active_steps"]),(16,[822]))
            frames[4]["active"]=True
            with self.assertRaisesRegex(ValueError,"coverage"):
                r.check(Path("sample"),0)
            frames[4]["active"]=False
            chain["calls"][-1]["active127"]["score"][5]="7"*64
            with self.assertRaisesRegex(ValueError,"live or v1"):
                r.check(Path("sample"),0)


if __name__=="__main__":
    unittest.main()
