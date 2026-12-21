"""Synthetic CPU controls, with no target service, hidden state or real logits."""
import json
from pathlib import Path
import tempfile
from types import ModuleType,SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch
from copy import deepcopy

import witness26 as w
import witness26_audit as audit
import test_native25 as fixtures
try:
    import torch
except ImportError:
    torch=None


def token(i):
    return w.OBS.token_hash([i])


def event():
    return w.OBS.Event(827,11,21,12,23,False,"rejected",token(0),False,32768+485,2)


def generated():
    module=ModuleType("sampler")
    exec(w.render(w.OBS.token_hash([11]*32768)),module.__dict__)
    module.__file__="mock.py"
    return module


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Observer(unittest.TestCase):
    def trace(self,choice=7,mask_top=False,tie=False):
        order=[1]*10+[0,1]
        scores=torch.zeros((23,13))
        scores[:,1]=2
        scores[21,7]=9 if choice==7 else 8
        scores[21,8]=9 if choice==8 or tie else 8
        scores[21,12]=10 if mask_top else 3
        original=scores.clone()
        meta=NS(num_draft_tokens=order,target_logits_indices=torch.tensor(list(range(0,20,2))+[21]),
                bonus_logits_indices=torch.tensor(list(range(1,20,2))+[20,22]),
                draft_token_ids=torch.zeros(11,dtype=torch.int64))
        module=generated()
        module._STEPS26=(2,)
        module._install21=lambda:None
        calls=[]
        class Processor:
            min_toks={11:(512,[1]*486,{12},False)}
            @module._hook21
            def apply(self,x,counts):
                calls.append("native")
                x[:,12]=-float("inf")
                return x
        returned=NS(sampled_token_ids=torch.tensor([[1,-1]]*11+[[choice,-1]]))
        def sample(r,x,metadata):
            calls.append("sample")
            y=x[metadata.target_logits_indices]
            self.assertIs(Processor().apply(y,metadata.num_draft_tokens),y)
            self.assertEqual(y[-1].argmax().item(),choice)
            return returned
        runner=type("Model",(),{"_sample":sample})
        modules={"tw_capture":NS(physical=lambda i:i+2,sha=lambda f:"fake"),
                 "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=runner)}
        with tempfile.TemporaryDirectory() as folder,patch.dict(sys.modules,modules),patch.object(
                torch.distributed,"get_rank",return_value=0),patch.object(
                torch,"npu",NS(current_device=lambda:0),create=True),patch.dict(
                "os.environ",{"Q38_OBSERVE":folder,"Q38_OBSERVE_LENGTH":"32768"}):
            module.register()
            module.register()
            r=runner()
            r.input_batch=NS(req_ids=list(range(12)),num_computed_tokens_cpu=[32768+485]*12)
            r.requests={i:NS(prompt_token_ids=[i]*32768) for i in range(12)}
            r.query_start_loc=NS(np=list(range(0,22,2))+[21,23])
            try:
                for _ in range(3):
                    self.assertIs(r._sample(scores,meta),returned)
            finally:
                for cell in runner._sample.__closure__:
                    if hasattr(cell.cell_contents,"close"):
                        cell.cell_contents.close()
            self.assertTrue(torch.equal(original,scores))
            self.assertEqual(calls,["sample","native"]*3)
            self.assertIsNone(module._scope21.get())
            head,before,frame,after=map(json.loads,(Path(folder)/"sample-0.jsonl").read_bytes().splitlines())
            self.assertIsNone(before["witness26"])
            self.assertIsNone(after["witness26"])
            frame["step"]=827
            return frame

    def observed(self,choice=7,mask_top=False,tie=False):
        return audit.frame(self.trace(choice,mask_top,tie),event(),487,token(choice),[token(12)])

    def test_exact_row_and_mask(self):
        item=self.observed(mask_top=True)
        self.assertTrue(item["raw_first_eos"] and item["raw_first_masked"])
        self.assertTrue(item["prior_matches_http"] and item["post_max"])
        self.assertFalse(item["raw_max"])
        z=item["scores"]
        self.assertEqual((z["index"],z["target"],z["calls"]),(21,10,1))
        self.assertEqual(z["mask"]["before"]["first"],[token(12),10.])
        self.assertEqual(z["mask"]["after"]["first"],[token(7),9.])
        self.assertEqual(z["mask"]["after"]["gap"],1.)

    def test_reject_tampering(self):
        original=self.trace()
        for case in ("raw","slot","index","changes","winner","sample"):
            record=deepcopy(original)
            point=record["witness26"]
            if case=="raw":
                point["raw"]["gap"]=3.
            elif case in ("slot","index"):
                point[case]+=1
            elif case=="changes":
                point["mask"]["changes"]=[]
            elif case=="winner":
                point["mask"]["after"]["first"][0]=token(12)
            else:
                record["results"][11][2]=token(8)
            with self.assertRaises(ValueError):
                audit.frame(record,event(),487,token(7),[token(12)])

    def test_pair_origin_and_ties(self):
        def report(frame):
            return dict(evidence=dict(frames=[frame]),diagnostic_context=True)
        p,b=fixtures.make(1,7),fixtures.make(3,8)
        x,y=report(self.observed()),report(self.observed(8))
        direct=audit.pair(p,b,x,y)
        self.assertTrue(direct["comparable"])
        self.assertEqual(direct["finding"],"winner_already_differs_before_mask")
        left,right=report(self.observed(7,True)),report(self.observed(8,True))
        masked=audit.pair(p,b,left,right)
        self.assertEqual(masked["finding"],"common_winner_masked_exposes_different_next_choices")
        self.assertEqual(audit.pair(p,b,report(self.observed(tie=True)),y)["finding"],
                         "post_mask_tie_present")
        b["layout"][824]=-3
        self.assertEqual(audit.pair(p,b,x,y)["finding"],"unmatched_context")

    def test_corrupt_target_mapping_and_nonfinite(self):
        x=generated()
        bad=NS(target_logits_indices=torch.tensor([1]),bonus_logits_indices=torch.tensor([0]))
        with self.assertRaisesRegex(RuntimeError,"indices"):
            x._Witness26(0,torch.ones(2,3),[1],bad)
        with self.assertRaisesRegex(RuntimeError,"logits"):
            x._top26(torch.tensor([2.,3.,float("nan")]).numpy(),0)


class Witness(unittest.TestCase):
    def test_pins_and_bad_prompt(self):
        for name,pin in w.SOURCES.items():
            self.assertEqual(w.digest(w.HERE/name),pin)
        with self.assertRaises(ValueError):
            w.render("wrong")
        self.assertEqual(w.STEPS,(826,827,828))
        self.assertEqual(w.FC.KEYS[audit.I],"request-26")


if __name__=="__main__":
    unittest.main()
