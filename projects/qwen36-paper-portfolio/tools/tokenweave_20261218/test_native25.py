"""Synthetic Q32 native A2 site, operator identity and conflict controls."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import native25 as n
import test_order24 as fixture
import test_launch22 as launcher
import test_stack_order22 as old


def make(index, value):
    Event=n.s.free.obs.Event
    layout=list(range(853))
    if index == 3:
        layout[830] = -1
    rows,events=[],[]
    for i,k in enumerate(n.FC.KEYS):
        ids=[7]*512
        if k == n.KEY:
            ids[n.POSITION-1]=value
        rows.append(dict(ids=ids, widths=[1]*512, submit=i, first=i+100, cached=0, request=i))
        events.append([Event(j+341,i,2*i,32,64,False,"rejected","draft",False,32768+j,2)
                       for j in range(512)])
    info=dict(owner=str(index),plan_sha256=str(index),sse_set_sha256=str(index))
    return dict(rows=rows,events=events,layout=layout,release=index*3,pid=index,
                summary=info,steps=layout)


class Native(unittest.TestCase):
    def setUp(self):
        self.a,self.a2,self.b=make(1,7),make(2,7),make(3,8)

    def test_native_agrees_with_a(self):
        out=n.diagnosis(self.a,self.a2,self.b)
        self.assertTrue(out["A1_A2"]["exact"] and not out["A2_B"]["exact"])
        self.assertEqual(out["witness"]["id_relation"],"B_differs")
        self.assertTrue(out["witness"]["matched_context"])
        self.assertEqual(out["A2_B"]["http"]["first_sampler_layout_difference"],831)
        self.assertEqual(out["A2_B"]["http"]["differences"][n.KEY]["first_difference"],487)
        self.assertNotIn('"draft": "draft"',json.dumps(out))

    def test_native_agrees_with_b_and_third(self):
        self.a2["rows"][n.FC.KEYS.index(n.KEY)]["ids"][486]=8
        self.a2["layout"]=self.b["layout"]
        out=n.diagnosis(self.a,self.a2,self.b)
        self.assertTrue(out["A2_B"]["exact"] and not out["A1_A2"]["exact"])
        self.assertEqual(out["finding"],"native_repeat_agrees_with_B_at_487")
        self.a2["rows"][n.FC.KEYS.index(n.KEY)]["ids"][486]=9
        out=n.diagnosis(self.a,self.a2,self.b)
        self.assertEqual(out["finding"],"third_value_at_487")
        self.assertFalse(out["A2_B"]["exact"] or out["A1_A2"]["exact"])

    def test_prior_output_or_draft_disables_local_finding(self):
        for what in ("ids","proposal","layout","role"):
            x=make(2,7)
            if what=="ids":
                x["rows"][3]["ids"][485]=4
            if what=="proposal":
                x["events"][3][486]=x["events"][3][486]._replace(draft="other")
            if what=="layout":
                x["layout"][826]=-1
            if what=="role":
                x["events"][4][485]=x["events"][4][485]._replace(role="bonus")
            out=n.diagnosis(self.a,x,self.b)
            self.assertFalse(out["witness"]["matched_context"])
            self.assertEqual(out["finding"],"changed_context_or_earlier_outputs")

    def test_duplicate_and_original_drift(self):
        with self.assertRaisesRegex(ValueError,"repeated"):
            n.diagnosis(self.a,self.a,self.b)
        self.b["rows"][n.FC.KEYS.index(n.KEY)]["ids"][1]=20
        with self.assertRaisesRegex(ValueError,"old conflict"):
            n.diagnosis(self.a,self.a2,self.b)

    def test_old_witness(self):
        item=n.s.nat.align(self.a,self.b)
        doc=dict(Aobs=dict(owner=n.A1),Bobs=dict(owner=n.B),length=n.s.Q32,
                 ordered_api_only=True,alignment=item)
        n.original(doc)
        item["http"]["first_sampler_layout_difference"]=829
        with self.assertRaisesRegex(ValueError,"original witness"):
            n.original(doc)
        with patch.object(n,"blob",return_value=b"{}"):
            with self.assertRaisesRegex(ValueError,"original report SHA"):
                n.reopen(None,None,None)


class NativeSite(unittest.TestCase):
    def test_q32_launch_and_raw_audit(self):
        fixture.Ordered.setUp(self)
        arm,pin=fixture.Ordered.native(self)
        with patch.object(n,"A1",arm["summary"]["owner"]):
            ctx=n.configure(self.ctx,arm)
        self.assertNotIn("tw_live.py",ctx.rendered)
        self.assertIn("tw_live.py",self.ctx.rendered)
        plan,_=n.expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        self.assertEqual(plan["plugin_env"]["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertEqual(plan["plugin_hashes"]["tw_wave.py"],self.ctx.binding["window"])
        self.assertEqual(plan["launcher_sha"],n.digest(n.__file__))
        with self.assertRaisesRegex(ValueError,"Q32 Aobs"):
            n.expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        def stage(ctx,role,ordered):
            root=ctx.scope/"replay"/role
            root.mkdir(parents=True)
            plan,tree=n.expected(ctx,root,role,1)
            env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
            self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
            n.base.q64.check_site(root,tree)
            old.emit(root/"ENTRY_PLAN.json",plan)
            return root
        site=NS(stage=stage,enqueue=old.admission)
        owner,pin2=launcher.Launch.observed_files(site,ctx,"Aobs",True)
        self.assertEqual(pin,pin2)
        for k in n.FC.KEYS[1:]:
            path=owner/"Aobs"/"client"/k
            raw=path/"response.sse"
            raw.write_bytes(raw.read_bytes().replace(b'"cached_tokens": 0',b'"cached_tokens": 16128'))
            receipt=path/"receipt.json"
            receipt.write_text(json.dumps(dict(n.s.read(receipt),sse_sha256=n.digest(raw))))
        a2=n.inspect(ctx,owner)
        self.assertEqual(a2["first"],ctx.keys[2:])
        self.assertEqual(a2["summary"]["workspace"]["expected_bytes"],0)
        (owner/"Bobs").mkdir()
        with self.assertRaisesRegex(ValueError,"non-native"):
            n.inspect(ctx,owner)


if __name__=="__main__":
    unittest.main()
