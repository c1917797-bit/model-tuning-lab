"""Synthetic CPU controls. No model or serving data."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import ModuleType,SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import trace26 as t
import test_order24 as fixture
import test_native25 as history
try:
    import torch
except ImportError:
    torch=None

digest=t.OBS.token_hash


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Observe(unittest.TestCase):
    def exercise(self,rank=0):
        prompt=[3]*32768
        mod=ModuleType("mock_site")
        mod.__file__="mock.py"
        exec(t.render(digest(prompt)),mod.__dict__)
        mod._STEPS26=(3,4)
        mod._install21=lambda:None
        calls=[]
        class Processor:
            @mod._hook21
            def apply(self,x,counts):
                x[:,10]=-float("inf")
                return x
        class Runner:
            def sample_tokens(self):
                state=self.execute_model_state
                self.execute_model_state=None
                return self._sample(state.logits,state.spec_decode_metadata)
            def _sample(self,logits,spec_decode_metadata):
                calls.append(1)
                if spec_decode_metadata:
                    processor=Processor()
                    processor.min_toks={0:(512,self.prior,{10},False)}
                    processor.apply(logits[:1].clone(),[1])
                logits.zero_()
                return self.result
        runner=NS(NPUModelRunner=Runner,__file__="runner.py")
        modules={"tw_capture":NS(physical=lambda k:k+2,
                 sha=lambda f:t.s.free.first.RUNNER if f=="runner.py" else "mock"),
                 "vllm_ascend.worker":NS(model_runner_v1=runner),
                 "vllm_ascend.worker.model_runner_v1":runner}
        ids=[2,4,5,7,9]
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(
                torch.distributed,"get_rank",return_value=rank),patch.object(
                torch,"npu",NS(current_device=lambda:rank),create=True),patch.dict(
                "os.environ",{"Q38_OBSERVE":tmp,"Q38_OBSERVE_LENGTH":"32768"}):
            mod.register()
            mod.register()
            r=Runner()
            r.requests={"r":NS(prompt_token_ids=prompt)}
            try:
                for start,q,n,draft,outputs in ((0,100,0,None,[0,-1]),
                        (100,32668,0,None,[2,-1]),(32768,2,1,4,[4,5]),
                        (32770,2,3,6,[7,-1]),(32771,1,4,None,[9,-1])):
                    r.prior=ids[:n]
                    active=prompt+r.prior+([draft] if draft else [])
                    r.input_batch=NS(req_ids=["r"],num_computed_tokens_cpu=[start],
                         num_prompt_tokens=[32768],num_tokens_no_spec=[32768+n],
                         token_ids_cpu=torch.tensor([active],dtype=torch.int32))
                    r.query_start_loc=NS(np=[0,q])
                    meta=NS(num_draft_tokens=[1],target_logits_indices=torch.tensor([0]),
                         bonus_logits_indices=torch.tensor([1]),draft_token_ids=torch.tensor([draft])) if draft else None
                    size=1+int(bool(draft))
                    x=torch.zeros(size,12)
                    x[0,outputs[0]]=3.
                    if size==2:
                        x[1,8]=5.
                    h=torch.arange(size*5120).reshape(size,5120).bfloat16()
                    r.execute_model_state=NS(logits=x,spec_decode_metadata=meta,sample_hidden_states=h)
                    r.result=NS(sampled_token_ids=torch.tensor([outputs]))
                    self.assertIs(r.sample_tokens(),r.result)
                    self.assertIsNone(mod._state26.get())
            finally:
                for cell in Runner._sample.__closure__:
                    if hasattr(cell.cell_contents,"close"):
                        cell.cell_contents.close()
            self.assertEqual(len(calls),5)
            data=(Path(tmp)/f"sample-{rank}.jsonl").read_bytes()
            self.assertNotIn(b"token_ids_cpu",data)
            return list(map(json.loads,data.splitlines()[1:])),ids,digest(prompt)

    def test_prefill_accept_reject_and_direct(self):
        frames,ids,key=self.exercise()
        self.assertIsNone(frames[0]["trace26"])
        self.assertEqual([len(x["trace26"]["scores"]) for x in frames[1:]],[1,2,1,1])
        self.assertEqual([x["witness26"] is not None for x in frames],[False,False,True,True,False])
        events=[t.OBS.Event(step,0,0,1,q,False,role,digest([d]) if d else None,accept,start,q)
                for step,q,role,d,accept,start in (
                  (2,32668,"prefill",None,None,100),(3,2,"accepted",4,True,32768),
                  (3,2,"bonus",None,None,32768),(4,2,"rejected",6,False,32770),
                  (5,1,"direct",None,None,32771))]
        result=[]
        for f in frames[1:]:
            result.extend(t.validate(f,f["trace26"],events,ids,len(result),3,key))
        self.assertEqual([x["flat"] for x in result],[0,0,1,0,0])
        self.assertNotEqual(result[1]["hidden"],result[2]["hidden"])
        self.assertNotEqual(result[1]["logits"],result[2]["logits"])
        for field in ("prefix","input_last","draft","end","witness"):
            frame=deepcopy(frames[3])
            if field=="witness":
                frame["witness26"]["raw"]["sha256"]="f"*64
            else:
                frame["trace26"][field]=None
            with self.assertRaises(ValueError):
                t.validate(frame,frame["trace26"],events,ids,3,3,key)

    def test_clip_and_nonzero_rank(self):
        frames,_,_=self.exercise(1)
        self.assertTrue(all(f["trace26"] is None for f in frames))
        mod=ModuleType("mock_site")
        exec(t.render("1"*64),mod.__dict__)
        point=dict(slot=0,previous=511,scores=[1,2])
        self.assertEqual(mod._commit26(point,[[2]])["scores"],[1])


class Audit(unittest.TestCase):
    def rows(self,arm):
        return [dict(position=i+1,step=e.step,slot=e.slot,offset=e.offset,flat=e.offset,
                     draft=e.draft,prefix=str(i),dtype="torch.float32",width=1024,role=e.role,
                     choice=v,hidden="a",logits="a") for i,(v,e) in enumerate(
                     zip(arm["rows"][t.I]["ids"],arm["events"][t.I]))]

    def test_first_and_future(self):
        x,y=history.make(1,7),history.make(3,8)
        xr,yr=self.rows(x),self.rows(y)
        yr[11]["hidden"]="b"
        yr[300]["logits"]="b"
        yr[488]["hidden"]="b"
        report=t.compare(x,y,xr,yr)
        self.assertEqual(report["comparable_rows"],487)
        self.assertEqual(report["prefix"]["hidden"],dict(count=1,first=12,step=352))
        self.assertEqual(report["prefix"]["logits"]["first"],301)
        self.assertEqual(report["prefix"]["choice"]["first"],487)
        self.assertEqual(report["observed_without_context_gate"]["hidden"]["count"],2)
        y["events"][3][11]=y["events"][3][11]._replace(draft="other")
        self.assertEqual(t.compare(x,y,xr,yr)["comparable_rows"],11)
        y["layout"][345]=-1
        self.assertEqual(t.compare(x,y,xr,yr)["comparable_rows"],5)

    def test_native_parent_sites(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        t.s.configure(p,a,None,"test",self.deploy)
        p.prompt=digest(p.prompts[t.I])
        p.rendered["tw_observe.py"]=t.w.sha(t.w.render(p.prompt))
        with patch.object(t.n,"A1",a["summary"]["owner"]):
            ctx=t.v.vanilla(p,a)
        body=t.render(p.prompt)
        for obj,arm,role in ((ctx,"A","Aobs"),(p,"P","Bobs")):
            t.attach(obj,arm,body)
            doc,_=t.expected(obj,Path("/plan")/role,role,1)
            self.assertEqual(doc["launcher_sha"],t.digest(t.__file__))
            self.assertEqual(doc["plugin_hashes"]["tw_observe.py"],t.w.sha(body))
            self.assertEqual("tw_live.py" in doc["plugin_hashes"],arm=="P")


if __name__=="__main__":
    unittest.main()
