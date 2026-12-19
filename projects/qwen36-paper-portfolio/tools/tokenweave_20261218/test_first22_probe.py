"""CPU contract tests for the Q64 append-only observer."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace as NS
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch=None

import first22_probe as first
import test_observe

token=first.observed.token_hash
original=(first.HERE/"tw_observe.py").read_bytes()
deployed=first.render(original)
pin=first.hashlib.sha256(deployed).hexdigest()


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Live(unittest.TestCase):
    def exercise(self,rank):
        mod=ModuleType("mock_site")
        mod.__file__="mock.py"
        exec(deployed,mod.__dict__)
        calls=[]
        snapshots=[]
        selected=mod._snapshot22

        def snapshot(rows,*args):
            snapshots.append(len(rows))
            return selected(rows,*args)
        mod._snapshot22=snapshot
        out=NS(sampled_token_ids=torch.tensor([[2,3],[4,-1],[1,-1]]))
        class Runner:
            def sample_tokens(self):
                state=self.execute_model_state
                self.execute_model_state=None
                return self._sample(state.logits,state.spec_decode_metadata)
            def _sample(self,logits,spec_decode_metadata):
                calls.append(1)
                logits.zero_()  # A snapshot taken too late cannot pass.
                return out
        module=NS(NPUModelRunner=Runner,__file__="runner.py")
        worker=NS(model_runner_v1=module)
        modules={"tw_capture":NS(physical=lambda k:k+2,
                   sha=lambda f:first.RUNNER if f=="runner.py" else pin),
                 "vllm_ascend.worker":worker,"vllm_ascend.worker.model_runner_v1":module}
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(
                torch.distributed,"get_rank",return_value=rank),patch.object(
                torch,"npu",NS(current_device=lambda:rank),create=True):
            obs=Path(tmp)/"q38_observe"
            obs.mkdir()
            with patch.dict("os.environ",{"Q38_OBSERVE":str(obs),"Q38_OBSERVE_LENGTH":"65536"}):
                mod.register()
                mod.register()
            r=Runner()
            r.input_batch=NS(req_ids=["d","p","f"],num_computed_tokens_cpu=[65537,0,65530])
            r.requests={k:NS(prompt_token_ids=[i]*65536) for i,k in enumerate(["d","p","f"])}
            r.query_start_loc=NS(np=[0,2,7,11])
            h=torch.arange(4*5120).reshape(4,5120).to(torch.bfloat16)
            logits=torch.tensor([[0.,2.,3.,1.,0.],[1.,2.,0.,4.,0.],[2.,4.,3.,1.,5.],[0.,8.,1.,2.,6.]])
            meta=NS(num_draft_tokens=[1,0,0],draft_token_ids=torch.tensor([2]),bonus_logits_indices=None)
            try:
                # The first call cannot access the target map or sync hidden/logit rows.
                r.execute_model_state=NS(logits=logits.clone(),spec_decode_metadata=meta,sample_hidden_states=h)
                self.assertIs(r.sample_tokens(),out)
                self.assertFalse((Path(tmp)/"q38_first22").exists())
                self.assertEqual(snapshots,[])
                r.input_batch.num_computed_tokens_cpu[2]=65532
                meta.bonus_logits_indices=torch.tensor([1,2,3])
                r.execute_model_state=NS(logits=logits.clone(),spec_decode_metadata=meta,sample_hidden_states=h)
                self.assertIs(r.sample_tokens(),out)
                self.assertEqual(calls,[1,1])
                head,earlier,last=map(json.loads,(obs/f"sample-{rank}.jsonl").read_bytes().splitlines())
                self.assertEqual((earlier["step"],last["step"]),(1,2))
                self.assertEqual(set(last),{"step","rank","rows","results"})
                folder=Path(tmp)/"q38_first22"
                if rank:
                    self.assertFalse(folder.exists())
                    self.assertEqual(snapshots,[])
                    return
                self.assertEqual(snapshots,[1])
                header,row=map(json.loads,(folder/"rank-0.jsonl").read_bytes().splitlines())
                self.assertEqual(header,dict(head,schema=first.SCHEMA,runner=first.RUNNER))
                self.assertEqual(row["flat"],3)
                self.assertEqual(row["offset"],7)
                self.assertEqual(row["margin"],2.)
                self.assertEqual((row["top1"],row["top2"]),(token([1]),token([4])))
                self.assertEqual(row["choice"],last["results"][2][2])
                self.assertEqual(row["step"],2)
                self.assertEqual(row["hidden"],mod._digest22(h[3],torch))
                self.assertEqual(row["logits"],mod._digest22(logits[3],torch))
            finally:
                for fn in (Runner._sample,Runner._sample.__wrapped__):
                    for cell in fn.__closure__:
                        if hasattr(cell.cell_contents,"close"):
                            cell.cell_contents.close()

    def test_selected_row_and_untouched_original_trace(self):
        self.exercise(0)

    def test_other_ranks_do_not_collect(self):
        self.exercise(1)


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frames,cases,shapes=test_observe.fixture(65536)
        events,_,steps,_=first.observed.bind(frames,cases,65536,shapes)
        layout=[[[token([k]),s,q,n] for k,s,q,n in f["rows"]] for f in frames]
        cls.arm=dict(events=list(events.values()),steps=steps,rows=list(cases.values()),layout=layout)
        cls.items=[]
        for i,evs in enumerate(events.values()):
            e=evs[0]
            rows=layout[e.step-1]
            cls.items.append(dict(step=e.step,slot=e.slot,prompt=token([i]),width=e.width,
                q=e.length,start=e.start,offset=e.offset,query_rows=e.rows,
                flat=sum(1+t[3] for t in rows[:e.slot]),score_rows=sum(1+t[3] for t in rows),
                top1=token([7]),top2=token([8]),margin=1.,choice=token([7]),
                hidden=dict(width=5120,dtype="torch.bfloat16",sha256="a"*64),
                logits=dict(width=12345,dtype="torch.float32",sha256="b"*64)))

    def test_preserve_source(self):
        self.assertTrue(deployed.startswith(original))
        with self.assertRaises(ValueError):
            first.render(original+b"\n")

    def test_reject_event_and_sse_drift(self):
        first._bind(self.arm,self.items)
        for k,bad in {"choice":token([8]),"margin":-1.,"flat":23,"step":1,"offset":128,
                      "q":8192,"score_rows":0,"prompt":token([0])}.items():
            items=deepcopy(self.items)
            items[2][k]=bad
            with self.assertRaises((KeyError,ValueError)):
                first._bind(self.arm,items)
        with self.assertRaises(ValueError):
            first._bind(self.arm,self.items[1:])

    def test_bind_files_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"old"/"Aobs"
            for d in ("site","q38_observe","q38_first22"):
                (root/d).mkdir(parents=True)
            data=dict(plugin_hashes={"tw_observe.py":pin})
            (root/"ENTRY_PLAN.json").write_text(json.dumps(data))
            (root/"site/tw_observe.py").write_bytes(deployed)
            header=dict(rank=0,logical=0,physical=2,source=pin,pid=42,length=65536)
            baseline=root/"q38_observe/sample-0.jsonl"
            baseline.write_text(json.dumps(header)+"\n")
            head=dict(header,schema=first.SCHEMA,runner=first.RUNNER)
            log=root/"q38_first22/rank-0.jsonl"
            log.write_text("\n".join(map(json.dumps,[head,*self.items])))
            summary=dict(owner="old",plan_sha256=first.digest(root/"ENTRY_PLAN.json"),
                         sse_set_sha256="set",trace_sha256={baseline.name:first.digest(baseline)})
            left=first.audit(root,dict(self.arm,summary=summary))
            baseline.write_text("changed")
            with self.assertRaises(ValueError):
                first.audit(root,dict(self.arm,summary=summary))
        right=deepcopy(left)
        right.update(role="Bobs",owner="new",trace_sha256="new-trace",sse_set_sha256="new-sse")
        row=right["records"]["request-04"]
        row["choice"]=row["top2"]
        row["hidden"]["sha256"]="f"*64
        result=first.compare(left,right)
        self.assertEqual(result["counts"]["same_hidden"],31)
        self.assertEqual(result["counts"]["same_logits"],32)
        self.assertEqual(result["counts"]["same_first_token"],31)
        self.assertEqual(result["first_mismatch_keys"],["request-04"])
        self.assertEqual(set(result["details"]),{"request-01","request-04"})
        self.assertNotIn(token([7]),json.dumps(result))
        with self.assertRaises(ValueError):
            first.compare(left,left)


if __name__=="__main__":
    unittest.main()
