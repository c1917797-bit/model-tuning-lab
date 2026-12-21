"""Synthetic CPU controls. No model or service data needed."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import q32native27 as q
import test_cross26_order as bundle
import test_native25 as previous
import test_q32free27 as free_controls

token=q.OBS.token_hash


def fixture(number,value=7):
    arm=previous.make(number,7)
    ids=arm["rows"][q.I]["ids"]
    ids[q.POS-1]=value
    rows=[]
    for j,(choice,ev) in enumerate(zip(ids,arm["events"][q.I])):
        rows.append(dict(position=j+1,step=ev.step,role=ev.role,prefix=token(ids[:j]),
                         draft=ev.draft,hidden="a"*64,logits="b"*64,dtype="torch.float32",
                         width=1234,slot=ev.slot,offset=ev.offset,flat=ev.offset,choice=token([choice]),
                         top=[[token([choice]),7.],[token([1]),2.]],gap=5.))
    return arm,rows


class Compare(unittest.TestCase):
    def test_exact_and_earlier_score(self):
        a,x=fixture(1)
        b,y=fixture(2)
        out=q.comparison(a,b,x,y)
        self.assertTrue(all(out["gates"].values()))
        self.assertTrue(out["at_280"]["within_comparable_prefix"])
        self.assertIsNone(out["first_id"])
        y[76]["hidden"]="c"*64
        result=q.comparison(a,b,x,y)
        self.assertTrue(result["gates"]["complete_http"])
        self.assertFalse(result["gates"]["all_target_rows"])
        self.assertEqual(result["first_fields"]["hidden"],77)
        self.assertEqual(result["scan"]["prefix"]["hidden"]["first"],77)

    def test_split_and_draft(self):
        a,x=fixture(1)
        b,y=fixture(2,8)
        out=q.comparison(a,b,x,y)
        self.assertEqual(out["first_id"],280)
        self.assertTrue(out["at_280"]["same_prior_ids"])
        self.assertTrue(out["at_280"]["within_comparable_prefix"])
        self.assertFalse(out["gates"]["complete_http"])
        other=b["events"][3]
        other[275]=other[275]._replace(draft="early")
        changed=q.comparison(a,b,x,y)
        self.assertFalse(changed["gates"]["all_events"])
        self.assertFalse(changed["at_280"]["within_comparable_prefix"])
        y[279]["choice"]=token([7])
        with self.assertRaisesRegex(ValueError,"record vs HTTP"):
            q.comparison(a,b,x,y)

    def test_historical_branch_needs_prefix(self):
        a=[7]*512
        m=a.copy()
        m[279]=8
        refs=dict(A=a,A2=a,P=a,V=m,M=m)
        self.assertEqual(q.relation(refs,a)["output_280"],"A1")
        self.assertEqual(q.relation(refs,m)["output_280"],"V_M")
        other=m.copy()
        other[50]=3
        self.assertEqual(q.relation(refs,other)["output_280"],"different_prefix")
        def read(path,width):
            key,=[k for k,v in q.free.REFS.items() if v in path.as_posix()]
            return {},refs[key]
        with patch.object(q,"read_sse",side_effect=read),patch.object(q,"digest",return_value="a"*64):
            self.assertEqual(q.historical(Path("/unused"),{})[0],refs)
            refs["P"]=other
            with self.assertRaisesRegex(ValueError,"historical A1"):
                q.historical(Path("/unused"),{})

    def test_old_output_is_never_used_for_admission(self):
        prompts=[[i] for i in range(34)]
        keys=list(map(token,prompts))
        order=keys[:2]+keys[:1:-1]
        layout=[[[k,0,512,0]] for k in order]
        self.assertEqual(q.s.nat.sequence(layout,keys),order)
        with self.assertRaises(ValueError):
            q.s.nat.sequence(layout[:-1],keys)


class Launch(unittest.TestCase):
    def setUp(self):
        free_controls.Launch.setUp(self)
        self.ctx.prompts=[[i] for i in range(34)]
        with patch.object(q.base,"setup",return_value=self.ctx):
            self.ctx=q.free.setup(self.d/"pressure02","Aobs")
        self.keys=list(map(token,self.ctx.prompts))
        self.source=dict(owner="mock-free-C",plan_sha256="a"*64,trace_sha256={"0":"d"*64},
                         layout_sha256="b"*64)
        self.pins={**self.ctx.rendered,"tw_live.py":"c"*64}

    def configured(self,keys):
        return q.configure(self.ctx,[[[k,0,512,0]] for k in keys],self.source,self.pins)

    def test_order_and_site(self):
        order=self.keys[:2]+self.keys[:1:-1]
        ctx=self.configured(order)
        plan,_=q.expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        self.assertTrue(plan["simultaneous"])
        self.assertFalse(plan["free_admission"])
        self.assertEqual(ctx.keys,order)
        self.assertEqual(plan["plugin_env"]["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertEqual(set(plan["plugin_hashes"]),{"tw_wave.py","tw_observe.py","tw_capture.py"})
        self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],self.pins["tw_observe.py"])
        self.assertEqual(plan["plugin_hashes"]["tw_wave.py"],q.sha(q.s.nat.render(order)))
        self.assertEqual(plan["launcher_sha"],q.digest(q.__file__))
        with self.assertRaisesRegex(ValueError,"Aobs"):
            q.expected(ctx,Path("/plan/Bobs"),"Bobs",1)

    def test_bad_observer(self):
        self.pins["tw_observe.py"]="0"*64
        with self.assertRaisesRegex(ValueError,"observer"):
            self.configured(self.keys)

    def test_native_service_binding(self):
        ctx=self.configured(self.keys)
        def stage(ctx,role,ordered):
            root=ctx.scope/"replay"/role
            root.mkdir(parents=True)
            plan,tree=q.expected(ctx,root,role,1)
            env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
            self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
            q.base.q64.check_site(root,tree)
            bundle.old.emit(root/"ENTRY_PLAN.json",plan)
            return root
        site=NS(stage=stage,enqueue=bundle.old.admission)
        owner,pin=bundle.launcher.Launch.observed_files(site,ctx,"Aobs",True)
        root=owner/"Aobs"
        for k in q.OBS.fc.KEYS[1:]:
            path=root/"client"/k
            wire=path/"response.sse"
            wire.write_bytes(wire.read_bytes().replace(b'"cached_tokens": 0',b'"cached_tokens": 16128'))
            receipt=path/"receipt.json"
            receipt.write_text(json.dumps(dict(q.s.read(receipt),sse_sha256=q.digest(wire))))
        with patch.dict(q.OBS.fc.INPUTS,{q.s.Q32:("input",pin,16128)}):
            arm=q.inspect(ctx,owner)
            self.assertEqual(arm["first"],ctx.keys[2:])
            self.assertEqual(arm["dispatched"],arm["first"])
            self.assertEqual(arm["summary"]["matched_http_tokens"],34*512)
            self.assertEqual(len(arm["events"][q.I]),512)
            (owner/"Bobs").mkdir()
            with self.assertRaisesRegex(ValueError,"non-native"):
                q.inspect(ctx,owner)


if __name__=="__main__":
    unittest.main()
