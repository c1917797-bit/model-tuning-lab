"""CPU validation without service inputs or device access."""
from copy import deepcopy
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

import drift28 as f
import test_fia27 as prior
import tw_capture

torch=prior.torch


class Binding(unittest.TestCase):
    def test_native_launcher(self):
        prior.fixture.Ordered.setUp(self)
        a,_=prior.fixture.Ordered.native(self)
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
        self.assertEqual(plan["natural_replay"]["drift28_full"],[23,35])
        self.assertEqual(plan["natural_replay"]["drift28_layers"],list(range(3,64,4)))

    def test_guard_drift(self):
        with patch.dict(f.PINS,{"drift28_probe.py":"1"*64}):
            with self.assertRaises((ValueError,RuntimeError)):
                f.render("1"*64)


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Site(unittest.TestCase):
    def setUp(self):
        prior.Site.setUp(self)
        m=self.m=ModuleType("mock_site28")
        exec(f.render("1"*64),m.__dict__)
        self.pos=torch.arange(25,dtype=torch.int64)
        self.positions=[[m.digest([i]) for i in range(25)]]
        self.device=NS()
        self.layer=3

    def execute(self,mutate=None,split=False):
        def op(**kw):
            self.log.append("call")
            self.calls+=1
            if mutate and self.calls<=2:
                mutate(kw,self.calls)
            if self.calls==1 and split:
                z=kw["query"].clone()
                z[22,4,0]=1
                return z,None
            return kw["query"],None
        self.m._prior_fx26=lambda *a:NS(finish=lambda:None)
        layer=self.layer
        device=self.device
        class Impl:
            _layer_name=f"language_model.model.layers.{layer}.self_attn.attn"
            def forward_fused_infer_attention(self,**kw):
                return device.torch_npu.npu_fused_infer_attention_score(**kw)
        layers=[NS(self_attn=NS(attn=NS(impl=Impl()))) for _ in range(64)]
        runner=NS(model=NS(model=NS(layers=layers)))
        attention=NS(AscendAttentionBackendImpl=Impl,__file__=self.m._ATTENTION26)
        tn=device.torch_npu=NS(npu_fused_infer_attention_score=op)
        device.__file__=self.m._DEVICE26
        mods={"vllm_ascend.attention":NS(attention_v1=attention),
              "vllm_ascend.device":NS(device_op=device)}
        initial=Impl.forward_fused_infer_attention
        with patch.dict(sys.modules,mods), patch.object(tw_capture,"sha",side_effect=lambda x:x):
            with self.m._Exit26() as stack:
                snap=self.m._attach_fx26(stack,self.report,self.m._thread26(),self.t,runner,self.pos)
                out=layers[layer].self_attn.attn.impl.forward_fused_infer_attention(**self.kw)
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
        self.assertEqual(self.log.count("sync"),3)
        self.point=self.report["drift28"][0]
        self.item=self.report["score_calls"][0]
        return self.inspect(self.point)

    def inspect(self,point):
        return f.inspect(point,self.item,self.lengths,self.positions)

    def test_tail_and_full_binding(self):
        obs=self.execute()
        self.assertTrue(obs["sampled_inputs_stable"])
        self.assertFalse(obs["full_slot11_kv"])
        self.assertEqual(obs["kv_start"],258*128)
        self.assertNotIn("data_ptr",str(self.report))
        self.assertEqual(obs["version_unavailable"],[])
        for layer in (23,35):
            self.setUp()
            self.layer=layer
            x=self.execute(split=True)
            self.assertTrue(x["full_slot11_kv"])
            self.assertEqual(x["kv_start"],0)
            self.assertTrue(x["sampled_inputs_stable"])
            self.assertEqual(x["repeat_delta"],[1]*5)
            self.assertEqual(x["first_repeat_delta"]["target"],[0,0,0,0,1,0])
            self.assertEqual(x["pair_distinct"],2)

    def test_changes_at_distinct_boundaries(self):
        def mutate(kw,i):
            if i==1:
                kw["query"][22,0,0]=2
                kw["value"][1,33246%128,1]=1
                self.pos[22]+=1
                self.stream=object()
            if i==2:
                kw["key"][1,33245%128,0,2]=3
                kw["block_table"][0,:2]=kw["block_table"][0,:2].flip(0)
                kw["atten_mask"][0,0]=1
                self.pos[22]-=1
        obs=self.execute(mutate)
        self.assertFalse(obs["sampled_inputs_stable"])
        self.assertEqual(obs["positions_match"],[True,False,True])
        self.assertEqual(obs["same_stream"],[True,False,False])
        self.assertEqual(set(obs["value_changes"][0]),{
            "query","query_pair","value.draft","positions"})
        self.assertEqual(set(obs["value_changes"][1]),{
            "key.target","block_table","mask","positions"})
        self.assertIn("query",obs["version_changes"][0])
        self.assertIn("positions",obs["version_changes"][1])

    def test_version_only_change(self):
        def mutate(kw,i):
            if i==1:
                kw["query"].add_(0)
        obs=self.execute(mutate)
        self.assertFalse(obs["sampled_inputs_stable"])
        self.assertEqual(obs["value_changes"],[[],[]])
        self.assertEqual(obs["version_changes"],[["query"],[]])

    def test_missing_counter(self):
        with torch.inference_mode():
            self.q=self.kw["query"]=torch.zeros_like(self.q)
            obs=self.execute()
        self.assertEqual(obs["version_unavailable"],["query"])

    def test_binding_and_hash_drift(self):
        def rebind(kw,i):
            if i==1:
                kw["query"].set_(kw["query"].clone())
        obs=self.execute(rebind)
        self.assertFalse(obs["sampled_inputs_stable"])
        self.assertEqual(obs["reference_changes"][1],["query"])
        for bad in ("snapshots","output_pairs","version","layer","start","mask"):
            point=deepcopy(self.point)
            if bad=="version":
                point["snapshots"][1]["versions"]["positions"]=-1
            elif bad=="layer":
                point["layer"]=5
            elif bad in ("start","mask"):
                point["snapshots"][1]["meta"]["kv_start" if bad=="start" else "mask_rows"]=0
            else:
                point[bad].pop()
            with self.assertRaises((ValueError,RuntimeError)):
                self.inspect(point)

    def test_invalid_page(self):
        self.kw["block_table"][11,0]=262
        with self.assertRaisesRegex(RuntimeError,"invalid live page index"):
            self.execute()

    def test_malformed_snapshot_keeps_original(self):
        self.kw["atten_mask"]=torch.ones(2,2,dtype=torch.int8)
        self.assertIsNone(self.execute())
        self.assertTrue(self.report["errors"][0].startswith("input_snapshot28."))


if __name__=="__main__":
    unittest.main()
