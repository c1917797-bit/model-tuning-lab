"""Synthetic CPU controls. No model, source inputs, or device needed."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import sys
import anchor25 as a
import test_gate25 as controls

N=7168


def segment(key,i,d,r):
    return dict(key=key,start=i*N,q=N,loc=[[d,N+d],[r,N+r]])


def fixture():
    event,rank,log,cmp,prior=controls.synthetic()
    prior["anchors"]=a.decisions(segment("independent",0,20,20),None)
    event["anchors"]=a.decisions(event["row"],prior)
    for old,new in zip(a.gate.MODES[1:],a.MODES[1:]):
        for s in a.SIDES:
            for entry in (event,prior):
                arms=entry["sides"][s]["arms"]
                arms[new]=arms.pop(old)
        delta=event["delta"]["changes"]
        delta[new]=delta.pop(old)
    return event,rank,log,cmp,prior


class AnchorTests(unittest.TestCase):
    def test_one_slot(self):
        prev=None
        for d,anchor,gap in [(20,20,0),(19,20,1),(18,20,2),(18,20,2),
                             (19,19,0),(16,16,0),(18,18,0),(16,18,2),
                             (15,15,0),(0,0,0),(64,64,0),(62,64,2)]:
            cur=a.advance(N,d,N+d,prev)
            self.assertEqual((cur["anchor"],cur["gap"]),(anchor,gap))
            prev=cur

    def test_interruption(self):
        for n,d,m in [(N,65,N+65),(N,16,N+17),(12,14,26)]:
            step=a.advance(n,d,m,a.advance(N,18,N+18))
            self.assertIsNone(step["anchor"])
            self.assertEqual(a.advance(N,16,N+16,step)["gap"],0)
            for mode in a.MODES:
                self.assertEqual(a.placement(mode,d,m,n,step),(d,m,0))
        for bad in [(N,-1,N),(N,8,N+7),(N,False,N),(0,1,1)]:
            with self.assertRaises(ValueError):
                a.advance(*bad)

    def test_prefix_independence_and_isolation(self):
        rows=[segment("x",0,18,20),segment("y",0,14,10),segment("x",1,18,18),
              segment("x",2,17,17),segment("y",1,12,8)]
        full=a.schedule(rows)
        self.assertEqual([x["A"]["gap"] for x in full],[0,0,0,1,2])
        self.assertEqual([x["R"]["gap"] for x in full],[0,0,2,0,2])
        for i in range(len(rows)):
            self.assertEqual(a.schedule(rows[:i+1]),full[:i+1])
        for j,s in enumerate(a.SIDES):
            changed=deepcopy(rows)
            for row in changed:
                row["key"]+="different"
                row["loc"][1-j]=[0,N]
            self.assertEqual([x[s] for x in a.schedule(changed)],[x[s] for x in full])

    def test_same_geometry_different_history(self):
        prior={"anchors":a.decisions(segment("start",0,18,20),None)}
        steps=a.decisions(segment("next",1,18,18),prior)
        def placements():
            return [row25.policy(k,18,7186,N) for s in a.SIDES for k in MODES]
        native=(18,7186,0)
        self.assertEqual(a.invoke(placements,steps),[native]*4+[(18,7186,2),(20,7188,0)])
        self.assertEqual(a.gate.MODES,("native","roll4","ceil4"))

    def test_service_audit(self):
        args=fixture()
        r=a.audit_row(*args)
        self.assertTrue(r["localized"])
        self.assertTrue(r["policies"]["roll_anchor"]["touched"])
        self.assertFalse(r["policies"]["pad_anchor"]["stable"])
        self.assertEqual(r["anchors"]["R"]["gap"],2)

    def test_tampering(self):
        for reason in ("noncausal anchor","placement","FLA carry","native endpoint"):
            args=fixture()
            event=args[0]
            arms=event["sides"]["R"]["arms"]
            if reason=="noncausal anchor":
                event["anchors"]["R"]["previous_d"]=19
            elif reason=="placement":
                arms["roll_anchor"]["geometry"][2]=1
            elif reason=="FLA carry":
                arms["pad_anchor"]["hashes"]["initial"]=controls.h("other")
            else:
                arms["native"]["hashes"]["ba"]=controls.h("other")
            with self.assertRaisesRegex(ValueError,reason):
                a.audit_row(*args)

    @unittest.skipIf(controls.t is None,"CPU torch unavailable")
    def test_worker_carries(self):
        t=controls.t
        t.set_num_threads(1)
        def project(ids,offset,total):
            z=lambda k:t.zeros(len(ids),k,dtype=t.bfloat16)
            return dict(norm_in=z(5120),ba=z(24),qkv=z(2560),z=z(1536),b=z(12),a=z(12))
        def gates(log,x,y,dt):
            return x.float()[None],y[None]
        def step(qkv,b,x,prior,weights):
            q=t.zeros(1,len(qkv),4,128,dtype=t.bfloat16)
            v=t.zeros(1,len(qkv),12,128,dtype=t.bfloat16)
            g,beta=gates(None,x,b,None)
            return dict(q=q,k=q,v=v,g=g,beta=beta,conv_out_state=v)
        calls=iter(range(1,13))
        def fla(**kw):
            return kw["v"],kw["initial_state"]+next(calls)
        gdn=SimpleNamespace(_get_fla_gdn_prefill_op=object,
            DeviceOperator=SimpleNamespace(fused_gdn_gating=gates,fla_gdn_prefill=fla))
        meta=SimpleNamespace(_build_non_spec_chunked_prefill_metadata=lambda *args,**kw:None)
        m=SimpleNamespace(project=project,gemm=lambda f,w,b:f[:,:24],weights={"ba":None})
        with patch.dict(sys.modules,{"vllm_ascend.ops.gdn_attn_builder":meta}), \
             patch.object(a.gate.conv24,"_native",return_value=gdn), \
             patch.object(a.gate.conv24,"replay",side_effect=step):
            previous=None
            for i in range(2):
                r=dict(start=i*4,q=4,loc=[[0,4],[2,6]])
                event,previous=a.probe(t,m,SimpleNamespace(A_log=None,dt_bias=None),r,[0]*8,previous)
                self.assertEqual(previous["anchors"],event["anchors"])
            values=[previous[s][k][0,0,0,0].item() for s in a.SIDES for k in a.MODES]
            self.assertEqual(values,[8,10,12,14,16,18])


if __name__=="__main__":
    unittest.main()
