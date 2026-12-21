"""Synthetic tests only. No NPU run, remote service, or timing evidence."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import q64free27 as z
import test_launch22 as launcher
import test_long26_order as old
import test_stack_order22 as ordered

token=z.OBS.token_hash


class Observer(unittest.TestCase):
    def exercise(self,rank=0):
        prompt=[3]*z.LENGTH
        module=ModuleType("mock_site")
        module.__file__="mock.py"
        body=z.render(z.p.blob(z.HERE/"tw_observe.py"),token(prompt))
        exec(body,module.__dict__)
        calls=[]

        class Runner:
            def sample_tokens(self):
                state=self.execute_model_state
                self.execute_model_state=None
                return self._sample(state.logits,state.spec_decode_metadata)

            def _model_forward(self):
                raise AssertionError("not a sampler call")

            def _sample(self,logits,spec_decode_metadata):
                calls.append(1)
                logits.zero_()
                return self.result

        runner=NS(NPUModelRunner=Runner,__file__="runner.py")
        modules={"tw_capture":NS(physical=lambda k:k+2,
                 sha=lambda f:z.p.free.first.RUNNER if f=="runner.py" else "mock"),
                 "vllm_ascend.worker":NS(model_runner_v1=runner),
                 "vllm_ascend.worker.model_runner_v1":runner,
                 "vllm.distributed":NS(get_tp_group=lambda:None)}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(
                torch.distributed,"get_rank",return_value=rank),patch.object(
                torch,"npu",NS(current_device=lambda:rank),create=True):
            obs=Path(tmp)/"q38_observe"
            obs.mkdir()
            with patch.dict("os.environ",{"Q38_OBSERVE":str(obs),"Q38_OBSERVE_LENGTH":"65536",
                                          "HCCL_DETERMINISTIC":"true"}):
                module.register()
                module.register()
            r=Runner()
            r.requests={"r":NS(prompt_token_ids=prompt)}
            try:
                for start,q,n,draft,outputs in ((0,100,0,None,[0,-1]),
                        (100,65436,0,None,[2,-1]),(65536,2,1,4,[4,5]),
                        (65538,2,3,6,[7,-1]),(65539,1,4,None,[9,-1]),(65583,1,48,None,[9,-1])):
                    active=prompt+[2]*n+([draft] if draft else [])
                    r.input_batch=NS(req_ids=["r"],num_computed_tokens_cpu=[start],
                         num_prompt_tokens=[65536],num_tokens_no_spec=[65536+n],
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
                    self.assertIsNone(module._state26.get())
            finally:
                for fn in (Runner._sample,Runner._sample.__wrapped__):
                    for cell in fn.__closure__:
                        if hasattr(cell.cell_contents,"close"):
                            cell.cell_contents.close()
            self.assertEqual(len(calls),6)
            data=(obs/f"sample-{rank}.jsonl").read_bytes()
            self.assertNotIn(b"_cpu",data)
            return list(map(json.loads,data.splitlines()[1:]))

    def test_prefill_draft_and_bonus(self):
        frames=self.exercise()
        self.assertEqual([len(x["trace27"]["scores"]) if x["trace27"] else 0 for x in frames],
                         [0,1,2,1,1,0])
        score=frames[2]["trace27"]["scores"][1]
        self.assertEqual((score["selected"],score["high"],score["margin"]),(0.,5.,5.))
        self.assertEqual(score["choice"],token([5]))
        self.assertEqual(frames[3]["trace27"]["draft"],token([6]))

    def test_rank_guard(self):
        self.assertTrue(all(x["trace27"] is None for x in self.exercise(2)))

    def test_prompt_pin(self):
        with self.assertRaises(ValueError):
            z.render(b"", "bad")


class Launch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old.Prior.setUpClass()
        cls.addClassCleanup(old.Prior.doClassCleanups)

    def setUp(self):
        prior=old.Prior()
        prior.setUp()
        self.addCleanup(prior.doCleanups)
        self.prior=prior
        self.root=prior.ctx.scope.resolve(strict=True)
        prior.owner=prior.owner.resolve(strict=True)
        launcher.emit(self.root/"window.json",[{}])
        ctx=ordered.Replay.context(NS(root=self.root,deploy=prior.d),65536)
        ctx.env={}
        ctx.env_sha=z.base.q64.sha_env(ctx.env)
        ctx.prompts=[[i]*65536 for i in range(34)]
        with patch.object(z.base,"setup",return_value=ctx):
            self.ctx,self.receipts=z.setup(prior.h,prior.frozen,prior.pin)

    def stage(self,ctx,role,ordered):
        folder=self.root/("mock-"+role)/role
        folder.mkdir(parents=True)
        plan,tree=z.expected(ctx,folder,role,1)
        env,pins=ctx.mp.stage(ctx.h,folder,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        self.assertNotIn("q38_wave",env["VLLM_PLUGINS"])
        self.assertTrue(plan["free_admission"])
        self.assertEqual(plan["launcher_sha"],z.digest(z.__file__))
        self.assertEqual("q38_weave" in env["VLLM_PLUGINS"],role=="Bobs")
        self.assertEqual(len(pins),6 if role=="Bobs" else 2)
        if role=="Bobs":
            self.assertEqual(pins["tw_lean.py"],z.q.m.LEAN)
            self.assertEqual(plan["stack_verification"],ctx.prior)
        z.base.q64.check_site(folder,tree)
        launcher.emit(folder/"ENTRY_PLAN.json",[plan])
        return folder

    def observed(self,role):
        class Fixture(NS):
            # Use frozen-width prompts in place of the old one-element stand-ins.
            def __setattr__(self,key,value):
                if key!="prompts":
                    super().__setattr__(key,value)
        ctx=Fixture(**vars(self.ctx))
        owner,pin=launcher.Launch.observed_files(self,ctx,role)
        root=owner/role
        candidate=role=="Bobs"
        if candidate:
            ordered.direct(root/"q38_weave",False)
            for path in (root/"q38_weave"/"vtc22").glob("*.jsonl"):
                path.write_bytes(path.read_bytes().replace(
                    z.s.SITE["vtc22.py"].encode(),z.q.m.SITE["vtc22.py"].encode()))
        directory=root/"q38_projection23"
        directory.mkdir()
        fx=z.p.fx
        for rank in range(4):
            path=root/"q38_observe"/f"sample-{rank}.jsonl"
            head,*frames=[json.loads(line) for line in path.read_bytes().splitlines()]
            header=dict(head,schema=fx.SCHEMA23,candidate=candidate,anchors=list(fx.ANCHORS23),
                        layer=0)
            events=[header]
            for step,meta,items in z.p.targets([r["rows"] for r in frames],candidate):
                for item in items:
                    item.setdefault("length",meta["rows"])
                    item.update(input=str(rank)*64,before="a"*64,after="b"*64)
                events.append(dict(meta,samples=items))
            launcher.emit(directory/f"rank-{rank}.jsonl",events)
            for frame in frames:
                frame["trace27"]=None
                if rank:
                    continue
                for slot,(key,start,q,count) in enumerate(frame["rows"]):
                    if key!=ctx.prompt or start+q<z.LENGTH:
                        continue
                    previous=0 if start<z.LENGTH else start+1-z.LENGTH
                    if previous>=z.LIMIT:
                        continue
                    scores=[]
                    flat=sum(1+r[3] for r in frame["rows"][:slot])
                    for j in range(1+count):
                        scores.append(dict(flat=flat+j,choice=token([7]),high=1.,second=0.,selected=1.,
                            margin=1.,ties=1,top1=token([7]),top2=token([9]),fp32="7"*64,
                            hidden=dict(width=5120,dtype="torch.bfloat16",sha256="a"*64),
                            logits=dict(width=12345,dtype="torch.float32",sha256="7"*64)))
                    frame["trace27"]=dict(slot=slot,input_start=start,q=q,end=z.LENGTH+previous,
                        prompt=key,previous=previous,draft=frame["results"][slot][4],scores=scores,
                        prefix=token([7]*previous),input_last=token([7 if previous else z.I]))
            path.write_bytes(z.q.encoded(head)+b"".join(z.q.encoded(frame) for frame in frames))
        self.assertEqual(str(root),str(root.resolve(strict=True)))
        new,_=z.expected(ctx,root.resolve(strict=True),role,1)
        original=json.loads((root/"ENTRY_PLAN.json").read_bytes())
        self.assertEqual({k:(original[k],new[k]) for k in original if original[k]!=new[k]}, {})
        with patch.dict(z.OBS.fc.INPUTS,{z.LENGTH:("input",pin,0)}):
            return z.inspect(ctx,owner,role,self.receipts),owner,pin

    def test_sse_and_projection_consistency(self):
        a,_,_=self.observed("Aobs")
        b,owner,pin=self.observed("Bobs")
        r=z.scan(a,b)
        self.assertIsNone(r["first_difference"])
        self.assertEqual(len(b[1]),48)
        self.assertEqual(b[1][26]["position"],27)
        self.assertEqual(b[1][26]["role"],"bonus")
        self.assertEqual(z.p.compare(a[0],b[0])["full"]["measured_exact"],31)
        self.assertEqual(b[0][0]["summary"]["vtc22"]["direct_calls"],192)
        path=owner/"Bobs/q38_observe/sample-0.jsonl"
        before=path.read_bytes()
        with patch.dict(z.OBS.fc.INPUTS,{z.LENGTH:("input",pin,0)}):
            for old_text,new in ((b'"ties": 1',b'"ties": 0'),
                                 (b'"previous": 1,',b'"previous": 2,'),
                                 (b'"selected": 1.0',b'"selected": 0.0')):
                self.assertIn(old_text,before)
                path.write_bytes(before.replace(old_text,new,1))
                with self.assertRaises(ValueError):
                    z.inspect(self.ctx,owner,"Bobs",self.receipts)
        path.write_bytes(before)
        b[0][0]["rows"][z.I]["ids"][26]=11
        b[1][26]["choice"]=token([11])
        b[1][24]["hidden"]="a different summary"
        b[1][28]["logits"]="after first output divergence"
        report=z.scan(a,b)
        self.assertEqual(report["first_difference"],27)
        changes=report["per_request_prefix_first_changes"]
        self.assertEqual(changes["hidden"],25)
        self.assertIsNone(changes["logits"])

    def test_both_arms(self):
        for role in ("Aobs","Bobs"):
            self.stage(self.ctx,role,False)


if __name__=="__main__":
    unittest.main()
