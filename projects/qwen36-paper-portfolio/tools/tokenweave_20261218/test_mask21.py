"""CPU contract tests with real torch; no service, device or private data."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch=None

import mask21 as mask
import mask21_probe as probe
import test_alt_wave as fixture
import test_observe

token=probe._tok21


@unittest.skipIf(torch is None,"CPU torch not available")
class NativeTrace(unittest.TestCase):
    def trace(self):
        raw=torch.tensor([[0.,6.,2.,9.],[0.,1.,2.,4.],[1.,2.,4.,0.],
                          [5.,6.,2.,1.],[0.,2.,4.,1.]])
        before=raw.clone()
        meta=NS(num_draft_tokens=[1,0,1],target_logits_indices=torch.tensor([0,3]),
                bonus_logits_indices=torch.tensor([1,2,4]),draft_token_ids=torch.tensor([0,1]))
        log=[]
        class Processor:
            min_toks={0:(512,[1],{3},False),2:(512,[1],{3},False)}
            def native(self,x,num_draft_tokens):
                log.append("min")
                x[:,3]=-float("inf")
                return x
            apply_with_spec_decode=probe._hook21(native)
        generated=ModuleType("mock_mask_observer")
        source=mask.render(mask.shadow.sampler((mask.HERE/"tw_observe.py").read_bytes()))
        exec(source,generated.__dict__)
        generated.__file__="mock.py"
        generated._install21=lambda:None
        Processor.apply_with_spec_decode=generated._hook21(Processor.native)
        returned=NS(sampled_token_ids=torch.tensor([[1,-1],[2,-1],[1,2]]))
        def sample(r,x,metadata):
            log.append("sampler")
            y=x[metadata.target_logits_indices].float()
            z=Processor().apply_with_spec_decode(y,metadata.num_draft_tokens)
            self.assertIs(y,z)
            self.assertEqual(z.argmax(dim=1).tolist(),[1,1])
            return returned
        runner=type("Model",(),{"_sample":sample})
        modules={"tw_capture":NS(physical=lambda i:i+2,sha=lambda f:"fake"),
                 "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=runner)}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(
                  torch.distributed,"get_rank",return_value=0),patch.object(
                  torch,"npu",NS(current_device=lambda:0),create=True),patch.dict(
                  "os.environ",{"Q38_OBSERVE":tmp,"Q38_OBSERVE_LENGTH":"32768"}):
            generated.register()
            generated.register()
            r=runner()
            r.input_batch=NS(req_ids=["a","b","c"],num_computed_tokens_cpu=[32768,0,32768])
            r.requests={i:NS(prompt_token_ids=[j]*32768) for j,i in enumerate(["a","b","c"])}
            r.query_start_loc=NS(np=[0,2,5,7])
            try:
                self.assertIs(r._sample(raw,meta),returned)
            finally:
                for cell in runner._sample.__closure__:
                    if hasattr(cell.cell_contents,"close"):
                        cell.cell_contents.close()
            self.assertEqual(log,["sampler","min"])
            self.assertTrue(torch.equal(before,raw))
            self.assertIsNone(generated._scope21.get())
            return json.loads((Path(tmp)/"sample-0.jsonl").read_bytes().splitlines()[1])

    def test_once_in_place_identity_and_actual_winner(self):
        frame=self.trace()
        masks=mask.inspect_frame(frame,{token(3)})
        self.assertEqual(masks[0]["changes"],[token(3)])
        self.assertEqual(masks[0]["before"],[token(3),9.,6.])
        self.assertEqual(masks[0]["after"],[token(1),6.,6.])
        self.assertEqual(masks[2]["before"],masks[2]["after"])
        self.assertEqual(frame["mask"]["picks"][2][1][:2],[4,token(2)])
        self.assertEqual(frame["results"][0][1],False)
        self.assertEqual(frame["results"][2][1],True)

    def test_damaged_trace(self):
        frame=self.trace()
        for field,bad in {"raw_equal":False,"only_mask":False,"minimum":511,"changes":[],
                          "before":[token(3),9.,5.],"index":2}.items():
            f=deepcopy(frame)
            f["mask"]["masks"][0][field]=bad
            with self.assertRaises(ValueError):
                mask.inspect_frame(f,{token(3)})
        for field,bad in {"calls":2,"targets":[0,4],"bonus":[2,1,4]}.items():
            f=deepcopy(frame)
            f["mask"][field]=bad
            with self.assertRaises(ValueError):
                mask.inspect_frame(f,{token(3)})

    def test_unrelated_logit_drift_and_missing_call(self):
        meta=NS(target_logits_indices=torch.tensor([0]),bonus_logits_indices=torch.tensor([1]))
        scores=torch.tensor([[4.,2.,1.],[2.,1.,5.]])
        step=probe._Scores21(scores,[1],meta)
        with self.assertRaises(RuntimeError):
            step.finish([[0]])
        col=scores[:1].clone()
        step.before(NS(min_toks={0:(512,[1],{2},False)}),col,[1])
        col[0,2]=-float("inf")
        col[0,1]+=1
        step.after(col)
        self.assertFalse(step.finish([[0]])["masks"][0]["only_mask"])
        with self.assertRaises(RuntimeError):
            step.before(None,col,[1])


class Audit(unittest.TestCase):
    def test_mask_explanation_keeps_exit_two(self):
        mocked=dict(raw_sampler_coverage_passed=False,numerical_gate_passed=False,
                    native_min_tokens=dict(post_target_selection_matches=True,
                                           counts=dict(raw_exceptions=2,mask_observed_on_exception=2)))
        output=StringIO()
        with patch.object(mask,"setup",return_value=(None,None)),patch.object(
                mask,"audit",return_value=mocked),patch.object(
                sys,"argv",["mask21.py","audit","--owner",".","--helpers",".","--workspace","."]),redirect_stdout(output):
            with self.assertRaises(SystemExit) as exc:
                mask.main()
        self.assertEqual(exc.exception.code,2)
        self.assertEqual(json.loads(output.getvalue()),mocked)

    def test_original_return_plan_and_no_sampler_bypass(self):
        site=fixture.TestAltWave()
        site.setUp()
        self.addCleanup(site.doCleanups)
        ctx=mask.private(mask.shadow.configure,Sources=mask.Sources)(site.context(32768),site.folder)
        plan,_=mask.expected(ctx,site.root/"Bobs","Bobs",1)
        self.assertTrue(plan["native_return"])
        self.assertEqual(plan["launcher_sha"],mask.digest(mask.__file__))
        self.assertEqual(plan["plugin_env"]["Q38_WEAVE_MODE"],"verify")
        self.assertEqual(plan["plugin_hashes"]["tw_live.py"],
                         mask.shadow.Sources(site.folder).rendered["tw_live.py"])
        self.assertNotEqual(plan["plugin_hashes"]["tw_observe.py"],mask.OBSERVER)

    def test_full_alignment_and_no_raw_credit(self):
        frames,cases,shapes=test_observe.fixture(32768)
        events,_,_,_=mask.observed.bind(frames,cases,32768,shapes)
        bound=dict(rows=list(cases.values()),events=list(events.values()))
        a,b,stop=map(token,[7,8,9])
        for frame in frames:
            masks=[]
            targets=[]
            bonus=[]
            picks=[]
            index=0
            ranking=[]
            for slot,(_,start,_,n) in enumerate(frame["rows"]):
                if n:
                    targets.append(index)
                    masks.append(dict(slot=slot,index=index,changes=[stop],stops=[stop],
                        raw_equal=True,only_mask=True,minimum=512,prior=start-32768+1,
                        before=[a,2.,2.],after=[a,2.,2.]))
                bonus.append(index+n)
                picks.append([[index+k,a,2.,2.,a] for k in range(n+1)])
                ranking.extend([[a,b,1.]]*(n+1))
                index+=n+1
            frame.update(mask=dict(masks=masks,targets=targets,bonus=bonus,picks=picks,
                                   calls=int(bool(targets))),ranking=ranking)
        ev=events[2][1]
        f=frames[ev.step-1]
        f["ranking"][0]=[stop,a,1.]
        f["mask"]["masks"][0]["before"]=[stop,3.,2.]
        f["mask"]["picks"][0][0]=[0,a,2.,3.,stop]
        doc=dict(comparison=dict(differences={}),scores=dict(pre_sample_token_rank=dict(other=1)),
                 raw_sampler_coverage_passed=False)
        out=mask.observations(bound,frames,doc,{stop})
        self.assertEqual(out["counts"]["matched_return_scores"],17408)
        self.assertEqual(out["counts"]["raw_exceptions"],1)
        self.assertEqual(out["counts"]["mask_observed_on_exception"],1)
        self.assertFalse(doc["raw_sampler_coverage_passed"])


if __name__=="__main__":
    unittest.main()
