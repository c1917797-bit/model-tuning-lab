"""CPU-only checks of the rendered S126 wrappers. All receipts stay in memory."""
from contextlib import contextmanager
from hashlib import sha256
from io import StringIO
import json
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import attach126 as a


ROWS=[("a",32800,2),("b",32816,2),("c",0,7168)]
CTX=NS(cudagraph_runtime_mode=NS(name="NONE"),capturing=False)


class Memory:
    def __init__(self):
        self.logs={}
        self.files={}

    def __truediv__(self,key):
        @contextmanager
        def write(mode,**kwargs):
            if mode=="x" and key in self.logs:
                raise FileExistsError(key)
            buf=StringIO()
            yield buf
            self.logs.setdefault(key,[]).append(json.loads(buf.getvalue()))
        return self.files.setdefault(key,NS(open=write,is_symlink=lambda:False))


class View:
    def __init__(self,src,**override):
        self.src=src
        vars(self).update(override)

    def __getattr__(self,key):
        return getattr(self.src,key)


def rendered():
    def need(ok,why):
        if not ok:
            raise RuntimeError(why)
    # Only the outer S60 worker is replaced. Exercise the real S126 source
    # transformation including its injected S123 control and layer check.
    blob=b"def dummy():\n"+a.observe97.ANCHOR+b"\n"
    env=dict(_os41=os,_json41=json,_sha41=sha256,_need41=need)
    with patch.object(a.observe97,"PARENT",sha256(blob).hexdigest()):
        exec(a.render(blob),env)
    return env


class Joint(unittest.TestCase):
    def setUp(self):
        env=self.env=rendered()
        self.root=Memory()
        self.ready=False
        self.ticks=0
        self.calls=[]
        self.run_count=0
        self.fail=None
        self.bad_weight=None
        self.skip=None
        stream=NS(wait_event=lambda e:None)
        case=self
        class Event:
            def __init__(self,enable_timing):
                case.assertTrue(enable_timing)
            def record(self):
                case.ticks+=1
                self.value=case.ticks
            def query(self):
                return case.ready
            def elapsed_time(self,end):
                return end.value-self.value
        self.t=NS(npu=NS(current_stream=lambda:stream,current_device=lambda:1,Event=Event,
                          is_current_stream_capturing=lambda:False),
                  distributed=NS(get_rank=lambda:1,get_world_size=lambda:4),
                  nn=NS(functional=NS(linear=lambda x,w:x)),cat=lambda xs:xs,
                  bfloat16="bf16",float32="fp32")
        self.layers=[]
        for i in range(64):
            w=NS(data_ptr=lambda i=i:i+1,shape=(128,5120))
            self.layers.append(NS(mlp=NS(gate_up_proj=NS(weight=w))))
        self.worker=NS(model=NS(language_model=NS(model=NS(layers=self.layers))))
        self.marker=object()
        def compute(t,d,profile=None):
            self.assertFalse(env["_control126"])
            for j in range(3):
                t.nn.functional.linear(None,d["wup"])
            for j in range(6):
                t.npu.current_stream().wait_event(j)
        flow=self.flow=NS(compute=compute)
        class Attention:
            def forward(self):
                return self.forward_fused_infer_attention()
            def forward_fused_infer_attention(self):
                case.assertFalse(env["_control126"])
        class GDN:
            def _forward_core(self):
                return gdn.DeviceOperator.fla_gdn_prefill(**case.kw)
        class Ascend(GDN):
            pass
        def issue(label):
            self.calls.append((self.index,label,tuple(env["_control126"])))
            if self.index==self.fail:
                raise LookupError("injected FLA failure")
            return tuple(NS(shape=s,device="npu",dtype=d) for s,d in
                         zip(env["_spec123"]([0,7168])[1],("bf16","fp32")))
        self.kw={k:NS(device="npu",shape=s,stride=lambda:(1,),clone=lambda:object())
                 for k,s in zip(("q","k","v","g","beta","initial_state"),env["_spec123"]([0,7168])[0])}
        def native(**kw):
            return issue("A" if kw["initial_state"] is self.kw["initial_state"] else "check")
        env.update(_bind123=lambda *args:(None,[]),_reason123=lambda *args:None,
                   _compare123=lambda *args:[0]*6,_hhk123=lambda *args,**kw:issue("H"))
        dev=NS(fla_gdn_prefill=native)
        gdn=NS(AscendGatedDeltaNetAttention=Ascend,DeviceOperator=dev)
        block=NS(gemm=lambda *args:None)
        merge=NS(place=lambda *args:None)
        self.att=Attention()
        self.gdn=Ascend()
        modules={"tw_capture":NS(View=View,physical=lambda r:r+2),
                 "tw_lean":flow,"tw_live":NS(flow=flow,Block=block),"vtc22":NS(Merge=merge),
                 "vllm_ascend.attention":NS(attention_v1=NS(_EXTRA_CTX=NS(
                     capturing=False,is_draft_model=False))),
                 "vllm_ascend.attention.attention_v1":NS(AscendAttentionBackendImpl=Attention),
                 "vllm_ascend.ops":NS(gdn=gdn),
                 "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn":
                     NS(QwenGatedDeltaNetAttention=GDN)}
        mock=patch.dict(sys.modules,modules)
        mock.start()
        self.addCleanup(mock.stop)
        self.originals=[(x,k,getattr(x,k)) for x,k in (
            (gdn,"DeviceOperator"),(flow,"compute"),(GDN,"_forward_core"),
            (Attention,"forward"),(Attention,"forward_fused_infer_attention"),
            (block,"gemm"),(merge,"place"))]
        self.ascend=Ascend

    def restored(self):
        for obj,key,original in self.originals:
            self.assertIs(getattr(obj,key),original,key)
        self.assertNotIn("_forward_core",vars(self.ascend))
        self.assertEqual(self.env["_control126"],[])

    def forward(self):
        self.run_count+=1
        for i in range(64):
            self.index=i
            if i%4==3:
                self.att.forward()
            elif i!=self.skip:
                self.gdn._forward_core()
            if i<63:
                w=self.layers[i if i!=self.bad_weight else i-8].mlp.gate_up_proj.weight
                self.flow.compute(self.t,dict(x=range(7172),wup=w,wq=NS(shape=(3584 if i%4==2 else 4096,))))
        return self.marker

    def joint(self,step,**kw):
        return self.env["_joint126"](self.t,self.worker,self.root,step,kw.get("rows",ROWS),
                                      kw.get("ctx",CTX),kw.get("call",self.forward))

    def test_complete_order_and_control_scope(self):
        # Warm the HHK geometry before the measured steps, as in the worker.
        self.assertIs(self.joint(531),self.marker)
        self.assertEqual(len(self.calls),49)
        self.assertFalse(self.env["_pending126"])
        for j,step in enumerate(range(532,579,3)):
            order=("AH","HA","HA","AH")[j%4]
            self.calls.clear()
            self.assertIs(self.joint(step),self.marker)
            self.restored()
            self.assertEqual(self.run_count,j+2)
            line,pair=self.env["_pending126"][-1]
            self.assertEqual((line["step"],line["order"],line["physical"]),(step,order,3))
            self.assertEqual([(v.offset,v.layer,v.arm) for v in pair],[(0,62,order[0]),(8,54,order[1])])
            expected=[]
            for i in range(64):
                if i%4==3:
                    continue
                tag=order[0] if i in (4,5,6) else order[1] if i in (12,13,14) else None
                expected.append((i,tag or "H",((tag,i),) if tag else ()))
            self.assertEqual(self.calls,expected)
            hit=self.root.logs["hhk123-r1.jsonl"][-1]
            self.assertEqual((hit["count"],hit["taken"],hit["checked"],hit["fallback"]),
                             (48,45,0,{"control":3}))
            for frame in pair:
                ms=frame.receipt()["ms"]
                self.assertEqual(ms["2/begin"],0)
                self.assertLess(ms["2/end"],ms["attention.start"])
                self.assertLess(ms["5/fla.end"],ms["done"])
                self.assertLess(ms["done"],ms["attention7.start"])
        self.assertNotIn("cycle126-r1.jsonl",self.root.logs)
        self.ready=True
        self.env["_flush126"](self.t,self.root)
        self.assertFalse(self.env["_pending126"])
        receipts=self.root.logs["cycle126-r1.jsonl"]
        self.assertEqual([x["step"] for x in receipts],list(range(532,579,3)))
        for rec in receipts:
            self.assertEqual([(v["offset"],v["arm"],v["n"]) for v in rec["cycles"]],
                             [(0,rec["order"][0],7172),(8,rec["order"][1],7172)])

    def test_exception_restores_native_and_hhk(self):
        for step,layer in ((532,4),(535,5),(538,14),(541,12)):
            self.fail=layer
            with self.assertRaisesRegex(LookupError,"injected"):
                self.joint(step)
            self.restored()
            self.assertEqual(self.calls[-1][0],layer)
            self.assertFalse(self.env["_pending126"])
            self.assertFalse(self.root.logs["hhk123-r1.jsonl"][-1]["completed"])
        self.assertEqual(self.run_count,4)

    def test_real_offset_and_gdn_index_checked(self):
        self.bad_weight=10
        with self.assertRaisesRegex(RuntimeError,"layer routing"):
            self.joint(532)
        self.restored()
        self.bad_weight=None
        self.skip=2
        with self.assertRaisesRegex(RuntimeError,"active GDN index"):
            self.joint(535)
        self.restored()
        self.assertFalse(self.env["_pending126"])

    def test_captured_decode_and_chain_do_not_enter_timing(self):
        calls=[]
        def one():
            calls.append(1)
            return self.marker
        for ctx in (NS(cudagraph_runtime_mode=NS(name="FULL")),
                    NS(cudagraph_runtime_mode=NS(name="NONE"),capturing=True)):
            self.assertIs(self.joint(532,ctx=ctx,call=one),self.marker)
        self.assertIs(self.joint(532,rows=ROWS[:2],call=one),self.marker)
        self.env["_mode109"]=lambda *args:"chain"
        self.env["_run109"]=lambda *args:args[-1]()
        self.assertIs(self.joint(822,call=one),self.marker)
        self.assertEqual(len(calls),4)
        self.assertEqual(self.root.logs,{})
        self.assertFalse(self.env["_pending126"])
        self.restored()


if __name__=="__main__":
    unittest.main()
