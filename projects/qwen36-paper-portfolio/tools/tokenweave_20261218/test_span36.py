"""CPU protocol checks for the Q64 15-cycle observer. No HCCL or NPU claims."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import span36 as s


def render(mode, plan):
    src = s.p.blob(s.HERE/"tw_observe.py")
    body = s.render(src,mode,plan)
    env = {"__file__":"tw_observe.py"}
    exec(body,env)
    return env,body


class Schedule(unittest.TestCase):
    def test_strata_and_repeated_heights(self):
        heights = [7170,7172]*128
        # The target is the first 7314, and 9 is too early to time that height.
        heights[7:9] = [7314,7314]
        plan = s.choose(heights)
        self.assertIn(7,plan["timed"])
        self.assertNotIn(8,plan["timed"])
        self.assertEqual(len(plan["timed"]),8)
        self.assertFalse(set(plan["control"]) & set(plan["timed"]))
        for pos,n in plan["timed"].items():
            first = heights.index(n)+1
            self.assertEqual(plan["control"][first],n)
            self.assertGreater(pos,first+1)
        with self.assertRaises(ValueError):
            s.choose([7170]*237)
        with self.assertRaises(ValueError):
            s.choose(list(range(7168,7680,2)))

    def test_render_and_eligibility(self):
        plan = s.choose([7170]*256)
        for mode in ("C","Z"):
            env,body = render(mode,plan)
            self.assertEqual(env["_mode36"],mode)
            self.assertEqual(env["_proof36"],{1:7170})
            self.assertEqual(env["_STEPS29"],(1,)+s.TARGETS)
            self.assertIn(b'Q38_WEAVE_MODE',body)
            self.assertIn(b'q38_span36',body)
            self.assertNotIn(b'_PACK28_SRC',body)
            for coords,expected in (([[0,7168],[65536,2]],True),
                                    ([[0,7168],[32768,2]],False),
                                    ([[0,7168],[65536,1]],False),
                                    ([[0,8056],[65536,10]],False)):
                self.assertEqual(s.eligible(coords),expected)
                self.assertEqual(env["_eligible29"](coords),expected)
        with patch.dict(s.PINS,{"span32.py":"0"*64}),self.assertRaises(ValueError):
            render("C",plan)


class Worker(unittest.TestCase):
    def invoke(self,mode,index,corrupt=False,abort=False):
        env,_ = render(mode,s.choose([7170]*256))
        class Attention:
            def forward(self):
                return None

        class Event:
            def __init__(self,enable_timing):
                self.enabled=enable_timing

            def record(self):
                self.tick=len(calls)

            def elapsed_time(self,other):
                return other.tick-self.tick

        class Matrix:
            shape=(8704,5120)
            dtype="bf16"

            def __init__(self,fmt):
                self.fmt=fmt

            def data_ptr(self):
                return id(self)

            def detach(self):
                return self

        class Mask:
            def __init__(self,ok):
                self.ok=ok

            def __and__(self,finite):
                return NS(all=lambda:self.ok and finite)

        class Result:
            dtype="bf16"

            def __init__(self,x,w):
                self.shape=(len(x),8704)
                self.fmt=w.fmt

            def view(self,dtype):
                return self

            def __eq__(self,ref):
                return Mask(not corrupt or self.fmt==ref.fmt)

        calls=[]
        conversions=[]
        emitted=[]
        main=object()
        def linear(x,w):
            calls.append(w.fmt)
            return Result(x,w)
        def cast(w,fmt):
            self.assertEqual((w.fmt,fmt),(2,29))
            conversions.append(w)
            return Matrix(fmt)
        def compute(lib,d):
            if abort and conversions:
                raise RuntimeError("interrupted")
            for n in (2304,2304,2562):
                out=lib.nn.functional.linear(range(n),d["wup"])
                emitted.append(out.fmt)
        flow=NS(compute=compute)
        layers=[NS(mlp=NS(gate_up_proj=NS(weight=Matrix(2))),
                   self_attn=NS(attn=NS(impl=Attention()))) for _ in range(64)]
        t=NS(bfloat16="bf16",int16="int16",isfinite=lambda x:True,
             stack=lambda flags:NS(cpu=lambda:NS(tolist=lambda:list(flags))),
             npu=NS(current_stream=lambda:main,memory_allocated=lambda:100,
                    Event=Event,is_current_stream_capturing=lambda:False),
             nn=NS(functional=NS(linear=linear)))
        def forward():
            for i,layer in enumerate(layers):
                if i%4==3:
                    layer.self_attn.attn.impl.forward()
                if i<63:
                    flow.compute(t,dict(x=range(7170),wup=layer.mlp.gate_up_proj.weight))
            return "complete"
        frame=env["_Frame29"](t,index,[[0,7168],[65536,2]])
        original=Attention.forward
        modules={"tw_lean":flow,
                 "torch_npu":NS(get_npu_format=lambda w:w.fmt,npu_format_cast=cast),
                 "vllm_ascend.attention.attention_v1":NS(AscendAttentionBackendImpl=Attention)}
        with patch.dict(sys.modules,modules):
            try:
                self.assertEqual(frame.invoke(forward,layers),"complete")
            finally:
                self.assertIs(flow.compute,compute)
                self.assertIs(Attention.forward,original)
        result=frame.receipt()
        self.assertEqual(result["pieces"],[[2304,2304,2562]]*60)
        self.assertEqual(len(result["ms"]),16)
        self.assertTrue(all(l.mlp.gate_up_proj.weight.fmt==2 for l in layers))
        self.assertEqual(len(set(map(id,conversions))),len(conversions))
        self.assertEqual(emitted[:9],[2]*9)
        return result,calls[9:],emitted[9:],len(conversions)

    def test_control_and_timed_branches(self):
        for mode in ("C","Z"):
            shadow,calls,outputs,casts=self.invoke(mode,1)
            self.assertEqual((shadow["variant"],shadow["checks"],shadow["failures"]),("check",180,[]))
            self.assertEqual((calls,outputs,casts),([29,2]*180,[2]*180,60))
            timed,calls,outputs,casts=self.invoke(mode,8)
            self.assertEqual((timed["variant"],timed["checks"],timed["failures"]),(mode,0,[]))
            self.assertEqual(casts,0 if mode=="C" else 60)
            self.assertEqual(calls,outputs)
            self.assertEqual(outputs,[2 if mode=="C" else 29]*180)
            self.assertEqual(timed["ms"],[12*i for i in range(16)])

    def test_shadow_records_drift_but_returns_native(self):
        shadow,_,outputs,_=self.invoke("Z",1,corrupt=True)
        self.assertEqual(shadow["failures"],list(range(180)))
        self.assertEqual(outputs,[2]*180)

    def test_exception_restores_both_hooks(self):
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            self.invoke("Z",8,abort=True)


class Evidence(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.owner=Path(temp.name)/"fresh"
        self.root=self.owner/"Bobs"
        self.probe=self.root/"q38_span36"
        traces=self.root/"q38_observe"
        self.probe.mkdir(parents=True)
        traces.mkdir()
        self.ctx=NS(scope=self.owner.parent,length=65536,rendered={"tw_observe.py":"observer"},
                    prior={"owner":"prior"},binding={})
        self.plan=s.choose([7170]*256)
        pins={}
        self.arm=dict(layout=[[["x",0,7168,0],["y",65536,2,1]] for _ in range(256)],
                      summary=dict(trace_sha256=pins))
        for r in range(4):
            hdr=dict(pid=r+22,physical=r+2,rank=r,source="observer")
            raw=json.dumps(hdr).encode()
            name=f"sample-{r}.jsonl"
            pins[name]=sha256(raw).hexdigest()
            (traces/name).write_bytes(raw)
            rows=[dict(index=j,n=7170,layout=s.span.base._layout29([[0,7168],[65536,2]]),
                       ms=[k*(r+1) for k in range(16)],variant="check" if j==1 else "Z",
                       checks=180 if j==1 else 0,failures=[],edges=60,pieces=[[2304,2304,2562]]*60,
                       before_bytes=200,live_sample_bytes=900 if j==1 else 210+r)
                  for j in (1,)+s.TARGETS]
            (self.probe/f"rank-{r}.json").write_text(json.dumps(dict(hdr,frames=rows)))

    def extract(self):
        return s.extract(self.ctx,self.owner,self.arm,self.plan,"Z")

    def change(self,index,**kw):
        file=self.probe/"rank-2.json"
        doc=json.loads(file.read_bytes())
        doc["frames"][index].update(kw)
        file.write_text(json.dumps(doc))

    def test_full_span_only(self):
        out=self.extract()
        self.assertEqual((out["checks"],out["failures"],out["max_live_delta"]),(720,[],13))
        self.assertEqual([x["index"] for x in out["samples"]],list(s.TARGETS))
        self.assertTrue(all(x["max_ms"]==60 and x["critical"]==3 for x in out["samples"]))
        self.assertEqual(out["anchors"],list(range(3,64,4)))
        self.assertTrue(out["device_only"])
        self.assertFalse(out["formal"])

    def test_reject_same_size_different_layout(self):
        self.arm["layout"][7][0][1]=2
        with self.assertRaisesRegex(ValueError,"sample layout"):
            self.extract()

    def test_reject_timed_checks_and_missing_shadow(self):
        self.change(1,checks=180)
        with self.assertRaisesRegex(ValueError,"frame scope"):
            self.extract()
        self.change(1,checks=0)
        self.change(0,checks=0)
        with self.assertRaisesRegex(ValueError,"frame scope"):
            self.extract()

    def test_reject_nonmonotonic_events(self):
        self.change(1,ms=[0.0]*16)
        with self.assertRaises(ValueError):
            self.extract()

    def test_replay_never_grants_full_numerical_credit(self):
        def guarded(ctx,owner,receipts):
            return ((self.arm,None,None),{})
        def compare(*args):
            return dict(replay_exact=True)
        with patch.object(s.old,"guarded",guarded),patch.object(s.old,"compare",compare):
            for failed in (False,True):
                if failed:
                    self.change(0,failures=[17])
                out=s.audit(self.ctx,self.owner,None,None,self.plan,"Z")
                self.assertEqual(out["same_input_ok"],not failed)
                self.assertTrue(out["replay_exact"])
                self.assertTrue(out["diagnostic_only"])
                for key in ("numerical_gate_passed","formal_performance","formal","free_admission"):
                    self.assertFalse(out[key])


if __name__=="__main__":
    unittest.main()
