"""Synthetic CPU controls of the private observer. No page, token or weight exports."""
from copy import deepcopy
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import fia27 as f
import test_order24 as fixture
import tw_capture
try:
    import torch
except ImportError:
    torch=None


def site():
    m=ModuleType("mock_site")
    exec(f.render("1"*64),m.__dict__)
    return m


class Binding(unittest.TestCase):
    def test_native_launcher(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        f.t.s.configure(p,a,None,"test",self.deploy)
        p.prompt=f.t.OBS.token_hash(p.prompts[f.t.I])
        p.rendered["tw_observe.py"]=f.w.sha(f.w.render(p.prompt))
        with patch.object(f.t.n,"A1",a["summary"]["owner"]):
            ctx=f.t.v.vanilla(p,a)
        with patch.object(f.t.v,"setup",return_value=(ctx,a,p)):
            native,_,_=f.setup(None,None)
        plan,_=f.expected(native,Path("/plan")/"Aobs","Aobs",1)
        self.assertEqual(plan["launcher_sha"],f.digest(f.__file__))
        self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],f.w.sha(f.render(p.prompt)))
        self.assertNotIn("tw_live.py",plan["plugin_hashes"])
        self.assertEqual(plan["natural_replay"]["fia27_sources"],f.PINS)

    def test_guard_drift(self):
        with patch.dict(f.PINS,{"fia27_probe.py":"1"*64}):
            with self.assertRaises((ValueError,RuntimeError)):
                f.render("1"*64)


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Site(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.m=site()
        self.stream=object()
        self.npu=NS(current_stream=lambda:self.stream,is_current_stream_capturing=lambda:False,
                    Event=lambda:NS(record=lambda:self.log.append("record"),
                                    synchronize=lambda:self.log.append("sync")))
        self.t=tw_capture.View(torch,npu=self.npu)
        self.log=[]
        self.calls=0
        self.report=dict(errors=[])
        self.q=torch.zeros(25,6,256,dtype=torch.bfloat16)
        # Provide an interleaved page view and poison all unrelated slots and tail.
        self.kv=torch.zeros(261,2,128,1,256,dtype=torch.bfloat16)
        self.kv[0]=float("nan")
        self.kv[1,:,33247%128:]=float("nan")
        self.kv[1,1,33246%128,0,0]=64
        blocks=torch.arange(260,0,-1,dtype=torch.int32)
        self.lengths=[33247]*13
        self.kw=dict(query=self.q,key=self.kv[:,0],value=self.kv[:,1].view(261,128,256),
                     atten_mask=torch.ones(2048,2048,dtype=torch.int8).triu(diagonal=1),
                     block_table=blocks.repeat(13,1),input_layout="TND",block_size=128,scale=0.0625,
                     actual_seq_lengths=list(range(2,25,2))+[25],actual_seq_lengths_kv=self.lengths,
                     num_heads=6,num_key_value_heads=1,sparse_mode=3)

    def execute(self,mutate=None,split=False):
        def op(**kw):
            self.log.append("call")
            self.calls+=1
            if self.calls==1:
                if mutate:
                    mutate(kw)
                if split:
                    z=self.q.clone()
                    z[22,4,0]=1
                    return z,None
                return self.q,None
            return kw["query"].clone(),None
        self.m._prior_fx26=lambda *a:NS(finish=lambda:None)
        class Impl:
            _layer_name="language_model.model.layers.19.self_attn.attn"
            def forward_fused_infer_attention(self,**kw):
                return device.torch_npu.npu_fused_infer_attention_score(**kw)
        layers=[NS(self_attn=NS(attn=NS(impl=Impl()))) for _ in range(64)]
        runner=NS(model=NS(model=NS(layers=layers)))
        attention=NS(AscendAttentionBackendImpl=Impl,__file__=self.m._ATTENTION26)
        tn=NS(npu_fused_infer_attention_score=op)
        device=NS(torch_npu=tn,__file__=self.m._DEVICE26)
        mods={"vllm_ascend.attention":NS(attention_v1=attention),
              "vllm_ascend.device":NS(device_op=device)}
        initial=Impl.forward_fused_infer_attention
        with patch.dict(sys.modules,mods), patch.object(tw_capture,"sha",side_effect=lambda x:x):
            with self.m._Exit26() as stack:
                snap=self.m._attach_fx26(stack,self.report,self.m._thread26(),self.t,runner)
                out=layers[19].self_attn.attn.impl.forward_fused_infer_attention(**self.kw)
            self.assertIs(Impl.forward_fused_infer_attention,initial)
            self.assertIs(tn,device.torch_npu)
            if split:
                self.assertEqual(float(out[0][22,4,0]),1.)
            else:
                self.assertIs(out[0],self.q)
            self.assertEqual(self.calls,8)
            self.assertEqual(self.log[0],"call")
            self.assertNotIn("sync",self.log)
            snap.finish()
        if self.report["errors"]:
            return None
        self.assertEqual(self.log.count("sync"),7)
        self.point=self.report["fia27"]
        self.item=self.report["score_calls"][0]
        return f.inspect(self.point,self.item,self.lengths)

    def test_reference_and_event_order(self):
        result=self.execute()
        self.assertTrue(result["stable_observed_inputs"])
        self.assertEqual(result["full_distinct"],1)
        self.assertEqual(result["max_abs_by_call"]["target"],[0.]*8)
        self.assertAlmostEqual(result["max_abs_by_call"]["draft"][0],64.0/33247)
        self.assertEqual(self.item["query"],self.point["snapshots"][0]["query_pair"])
        self.assertNotIn("data_ptr",str(self.report))
        missing=deepcopy(self.point)
        missing["snapshots"].pop()
        with self.assertRaises((RuntimeError,ValueError)):
            f.inspect(missing,self.item,self.lengths)
        with self.assertRaises((RuntimeError,ValueError)):
            f.inspect(self.point,self.item,[33245]*13)

    def test_first_call_output_split(self):
        result=self.execute(split=True)
        self.assertTrue(result["stable_observed_inputs"])
        self.assertEqual(result["repeat_target"],[1]*5)
        self.assertEqual(result["repeat_draft"],[0]*5)
        self.assertEqual(result["pair_distinct"],2)
        self.assertEqual(result["max_abs_by_call"]["target"],[1.]+[0.]*7)

    def test_transient_mutation_at_first(self):
        def mutate(kw):
            kw["query"][22,0,1]=1
            kw["key"][1,33245%128,0,2]=3
            kw["value"][1,33246%128,2]=4
            kw["atten_mask"][0,0]=1
            kw["block_table"][0,:2]=kw["block_table"][0,:2].flip(0)
            self.stream=object()
        result=self.execute(mutate)
        self.assertFalse(result["stable_observed_inputs"])
        self.assertEqual(set(result["boundary_changes"][0]),{
                         "key.target","value.draft","query","query_pair","mask","block_table"})
        self.assertFalse(any(result["same_stream"][1:]))
        self.assertFalse(any(result["reference_changes"]))
        self.assertIsNone(result["max_abs_by_call"])

    def test_malformed_snapshot_keeps_original(self):
        self.kw["atten_mask"]=torch.ones(2,2,dtype=torch.int8)
        self.assertIsNone(self.execute())
        self.assertTrue(self.report["errors"][0].startswith("input_snapshot."))

    def test_bad_pages_never_count(self):
        self.kw["block_table"][11,0]=262
        with self.assertRaisesRegex(RuntimeError,"invalid live page index"):
            self.execute()

    def test_new_binding_same_values(self):
        # The same reference can be reallocated in-place. Check its storage too.
        def rebind(kw):
            kw["key"].set_(kw["key"].clone())
        result=self.execute(rebind)
        self.assertTrue(result["stable_data"])
        self.assertFalse(result["stable_observed_inputs"])
        self.assertEqual(result["reference_changes"][1],["key"])


if __name__=="__main__":
    unittest.main()
