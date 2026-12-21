"""Synthetic CPU dispatch controls. Does not claim an NPU dispatch or graph replay."""
from pathlib import Path
import tempfile
from types import ModuleType,SimpleNamespace as NS
import json
import sys
import unittest
from unittest.mock import patch

import dispatch26 as d
import test_order24 as fixture
try:
    import torch
except ImportError:
    torch=None


def site():
    m=ModuleType("mock_site")
    m.__file__="mock.py"
    exec(d.render(d.OBS.token_hash([11]*32768)),m.__dict__)
    return m


def fake_geometry():
    rows=[dict(ids=[i+20]*512) for i in range(13)]
    tokens,positions=[],[]
    frame=dict(rows=[],results=[])
    for i in range(13):
        n=int(i<12)
        start=33245 if n else 33278
        tokens.append(i+20)
        if n:
            tokens.append(i)
        positions.extend(range(start,start+1+n))
        frame["rows"].append([str(i),start,n+1,n])
        frame["results"].append([1,False,"","",d.OBS.token_hash([i]) if n else None])
    return rows,frame,tokens,positions


class Audit(unittest.TestCase):
    def test_device_receipt_and_rank(self):
        rows,frame,tokens,positions=fake_geometry()
        self.assertTrue(d.geometry(frame,"11"))
        a,b=d.device_expected(frame,{str(i):i for i in range(13)},rows)
        digest=lambda values:[d.OBS.token_hash([i]) for i in values]
        self.assertEqual((a,b),(digest(tokens),digest(positions)))
        self.assertEqual(a[22],digest([31])[0])
        self.assertEqual(a[23],digest([11])[0])
        info=dict(context=dict(mode="FULL",descriptor=dict(num_tokens=32)),
                  device=dict(tokens=a.copy(),positions=[b,b,b]),width=13,lengths=[2]*12+[1],
                  input_shape=[32],position_shape=[3,32],padded=32,wrapper=[],errors=[],
                  projections=[],fx_functions=0)
        self.assertTrue(d.verify(info,a,b)["device_bound"])
        self.assertFalse(d.verify(info,a,b)["projection_complete"])
        info["device"]["tokens"][23]=a[22]
        self.assertFalse(d.verify(info,a,b)["device_bound"])
        self.assertFalse(d.verify(None,a,b)["observed"])

    def test_first_boundary_and_missing(self):
        def data():
            return [[dict(layer=i,kind=k,input="x",local="y",after="z") for i in range(64)
                     for k in ("o","down")] for _ in range(4)]
        x,y=data(),data()
        y[2][8]["local"]="first"
        y[0][8]["after"]="second"
        common=dict(ranks=[],device_bound=True,projection_complete=True)
        scan=dict(comparable_rows=479,prefix={k:dict(first=479) for k in ("hidden","logits")})
        out=d.compare((common,x),(common,y),scan)
        self.assertEqual(out["first_observed_boundary"],
                         dict(layer=4,kind="o",stage="local",ranks=[2]))
        scan["comparable_rows"]=478
        self.assertFalse(d.compare((common,x),(common,y),scan)["projection_comparable"])

    def test_plan_paths(self):
        fixture.Ordered.setUp(self)
        a,_=fixture.Ordered.native(self)
        p=self.ctx
        d.s.configure(p,a,None,"test",self.deploy)
        p.prompt=d.OBS.token_hash(p.prompts[d.t.I])
        p.rendered["tw_observe.py"]=d.w.sha(d.w.render(p.prompt))
        with patch.object(d.t.n,"A1",a["summary"]["owner"]):
            ctx=d.t.v.vanilla(p,a)
        with patch.object(d.t.v,"setup",return_value=(ctx,a,p)):
            native,_,parent=d.setup(None,None)
        for obj,role in ((native,"Aobs"),(parent,"Bobs")):
            plan,_=d.expected(obj,Path("/plan")/role,role,1)
            self.assertEqual(plan["launcher_sha"],d.digest(d.__file__))
            self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],d.w.sha(d.render(p.prompt)))
            self.assertEqual("tw_live.py" in plan["plugin_hashes"],role=="Bobs")


@unittest.skipIf(torch is None,"CPU torch unavailable")
class Observer(unittest.TestCase):
    def test_eager_projection_link(self):
        m=site()
        class Weight:
            def __init__(self,width,num):
                self.shape=(5120,width)
                self.num=num
            def data_ptr(self):
                return self.num
        layers=[NS(self_attn=NS(o_proj=NS(weight=Weight(1536,2*i))),
                   mlp=NS(down_proj=NS(weight=Weight(4352,2*i+1)))) for i in range(64)]
        record=dict(errors=[])
        probe=m._Projections26(torch,NS(model=NS(model=NS(layers=layers))),record,"tp")
        x=torch.zeros(25,1536,dtype=torch.bfloat16)
        y=torch.zeros(25,5120,dtype=torch.bfloat16)
        self.assertIs(probe.gemm(lambda *_:y,x,layers[0].self_attn.o_proj.weight),y)
        def reduce(z,group):
            z[22,4]=3
            return z
        self.assertIs(probe.reduce(reduce,y,"tp"),y)
        probe.finish()
        self.assertFalse(record["errors"])
        row=record["projections"][0]
        self.assertNotEqual(row["local"],row["after"])

    def exercise(self,capturing=False,fail=False):
        mod=site()
        desc=NS(num_tokens=32,uniform=False,num_reqs=13)
        ctx=NS(cudagraph_runtime_mode="NONE",batch_descriptor=desc,capturing=capturing)
        calls=[]
        class Wrapper:
            runtime_mode="FULL"
            def __call__(self):
                calls.append("model")
                if fail:
                    raise RuntimeError("native failure")
                return "ok"
        original=Wrapper.__call__
        class Runner:
            def sample_tokens(self):
                pass
            def _sample(self,logits,spec_decode_metadata):
                calls.append("sample")
                return NS(sampled_token_ids=torch.tensor([[77,-1]]*13))
            def _model_forward(self,padded,ids,positions,*a):
                return Wrapper()()
        m=NS(NPUModelRunner=Runner,__file__="runner.py")
        acl=NS(ACLGraphWrapper=Wrapper,__file__="acl.py")
        files={"runner.py":mod._RUNNER26,"acl.py":mod._ACL26,"ctx.py":mod._CONTEXT26}
        modules={"tw_capture":NS(physical=lambda k:k+2,sha=lambda f:files.get(f,"other")),
                 "vllm_ascend.worker":NS(model_runner_v1=m),
                 "vllm_ascend.worker.model_runner_v1":m,
                 "vllm":NS(forward_context=NS(get_forward_context=lambda:ctx,__file__="ctx.py")),
                 "vllm_ascend.compilation":NS(acl_graph=acl)}
        rows,frame,tokens,positions=fake_geometry()
        p=torch.tensor(positions)
        x=torch.tensor(tokens)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,modules),patch.object(
                torch.distributed,"get_rank",return_value=1),patch.object(
                torch,"npu",NS(current_device=lambda:1,is_current_stream_capturing=lambda:False),create=True),patch.dict(
                "os.environ",{"Q38_OBSERVE":tmp,"Q38_OBSERVE_LENGTH":"32768"}):
            mod._snap_device26=lambda ids,pos,t:(ids,pos)
            mod._attach_fx26=lambda *args:None
            mod.register()
            mod.register()
            r=Runner()
            r.requests={i:NS(prompt_token_ids=[i]*32768) for i in range(13)}
            r.input_batch=NS(req_ids=list(range(13)),num_computed_tokens_cpu=[row[1] for row in frame["rows"]])
            r.query_start_loc=NS(np=list(range(0,25,2))+[25])
            self.assertEqual(r._model_forward(32,x,p),"ok")
            self.assertIsNone(mod._dispatch26)
            cell=dict(zip(Runner._sample.__code__.co_freevars,Runner._sample.__closure__))
            cell["serial"].cell_contents=822
            self.assertEqual(r._model_forward(32,x,p),"ok")
            self.assertIs(Wrapper.__call__,original)
            meta=NS(num_draft_tokens=[1]*12+[0])
            try:
                r._sample(torch.zeros(25,100),meta)
            finally:
                for c in cell.values():
                    if hasattr(c.cell_contents,"close"):
                        c.cell_contents.close()
            self.assertIsNone(mod._dispatch26)
            self.assertEqual(calls,["model","model","sample"])
            frame=json.loads((Path(tmp)/"sample-1.jsonl").read_bytes().splitlines()[1])
            return frame["dispatch26"]

    def test_only_823_and_skip_capture(self):
        info=self.exercise()
        self.assertFalse(info["errors"])
        self.assertEqual(info["wrapper"][0]["mode"],"NONE")
        self.assertEqual(info["wrapper"][0]["wrapper_mode"],"FULL")
        self.assertEqual(len(info["device"]["tokens"]),25)
        capture=self.exercise(capturing=True)
        self.assertIsNone(capture["device"])
        self.assertEqual(capture["wrapper"],[])


if __name__=="__main__":
    unittest.main()
