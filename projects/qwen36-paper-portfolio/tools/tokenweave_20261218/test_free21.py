"""CPU contract checks only. These fixtures never count as numerical evidence."""
import json
import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import free21 as shadow
import free21_witness as witness
import test_alt_wave as fixture
from test_alt_live import Graph, Rows, add, passthrough, permute


class NativeReturn(unittest.TestCase):
    def setUp(self):
        self.site=fixture.TestAltWave()
        self.site.setUp()
        self.addCleanup(self.site.doCleanups)
        self.sources=shadow.Sources(self.site.folder)

    def test_only_free_bobs(self):
        ctx=shadow.configure(self.site.context(32768),self.site.folder)
        root=self.site.root/"Bobs"
        root.mkdir()
        plan,tree=shadow.expected(ctx,root,"Bobs",1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        shadow.base.q64.check_site(root,tree)
        self.assertEqual(pins,self.sources.rendered)
        self.assertEqual(env["Q38_WEAVE_MODE"],"verify")
        self.assertEqual(env["VLLM_PLUGINS"],"base,q38_observe,q38_weave")
        self.assertTrue(plan["native_return"])
        self.assertFalse(plan["formal_comparison"])
        self.assertEqual(plan["reused_A"],shadow.CONTROL_OWNER)
        for args in (("Aobs",32768),("Bobs",65536)):
            with self.assertRaises(ValueError):
                shadow.spec(*args)
        with self.assertRaises(ValueError):
            shadow.native_return((self.site.folder/"tw_live.py").read_bytes()+b"\n")
        with self.assertRaises(ValueError):
            shadow.sampler(self.sources.files["tw_observe.py"])

    def test_candidate_edges_and_return_identity(self):
        for fault in (None,"packed","norm","projection","residual"):
            with self.subTest(fault=fault):
                self.chain(fault)

    def chain(self,fault):
        idx,inv=(2,0,3,1),(1,3,0,2)
        original=native=Rows([4,8,2,6])
        x=Rows([5,3,1,7])
        candidate=hidden=projected=None

        def norm(y,res,w,bias,eps):
            nonlocal native,hidden
            if w=="one":
                self.assertIs(res,native)
            r=add(y,res)
            h=Rows(r.v)
            if w=="two":
                native,hidden=r,h
            return h,None,r

        def corrupt(r):
            return Rows([r.v[0]^1,*r.v[1:]])

        def compute(t,d,ar,norm,order,k,stream):
            nonlocal candidate
            i=block.layer
            self.assertEqual((d["packed_in"],d["packed_out"]),(i!=0,i!=62))
            self.assertIs(d["res"],candidate if i else original)
            r=permute(d["res"],inv) if i else original
            u=add(d["x"],r)
            v=add(u,u)
            candidate=permute(v,idx) if i<62 else v
            if (fault=="packed" and i==7) or (fault=="residual" and i==62):
                candidate=corrupt(candidate)
            return dict(norm2=corrupt(v) if fault=="norm" and i==7 else Rows(v.v),
                        q=corrupt(v) if fault=="projection" and i==7 else Rows(v.v),
                        res2=candidate)

        def project(h,w):
            nonlocal projected
            self.assertIs(h,hidden)
            projected=Rows(h.v)
            return projected

        mod=ModuleType("shadow_cpu")
        with patch.dict(sys.modules,{"tw_lean":NS(compute=compute)}):
            exec(self.sources.files["tw_live.py"],mod.__dict__)
        t=NS(bfloat16="bf16",int16="int16",isfinite=lambda x:True,
             index_select=lambda y,dim,order:permute(y,order))
        weights=[Rows([i]) for i in range(63)]
        up,down,q=Rows([80]),Rows([81]),Rows([82])
        mapping={w.data_ptr():(i,up.data_ptr(),down.data_ptr(),q) for i,w in enumerate(weights)}
        args=t,NS(unique_name="tp"),mapping,4,(idx,inv),2,None
        with self.assertRaises((ValueError,RuntimeError)):
            mod.Block(*args,False)
        block=mod.Block(*args,True)

        def forward():
            r=original
            for w in weights:
                z=block.gemm(passthrough,x,w)
                z=block.reduce(passthrough,z,"tp")
                h,_,inner=block.norm(norm,z,r,"one",None,1e-6)
                h=block.gemm(passthrough,h,up)
                h=block.swiglu(passthrough,h)
                h=block.gemm(passthrough,h,down)
                h=block.reduce(passthrough,h,"tp")
                h,_,r=block.norm(norm,h,inner,"two",None,1e-6)
                self.assertIs(h,hidden)
                self.assertIs(block.gemm(project,h,q),projected)
            self.assertIs(r,native)

        block.run(Graph,forward)
        self.assertEqual((block.alt_links,block.native_returns,len(block.flags)),(62,127,189))
        first=next((i for i,v in enumerate(block.flags) if not v),None)
        self.assertEqual(first,{None:None,"packed":21,"norm":22,"projection":23,"residual":186}[fault])

    def test_pre_sample_copy_before_original(self):
        body=self.sources.files["tw_observe.py"]
        self.assertLess(body.index(b"torch.topk("),body.index(b"out = old("))
        log=[]
        class Host:
            shape=(2,4)
            def detach(self):
                log.append("snapshot")
                return self
            def cpu(self):
                return self
            def float(self):
                return self
            def dim(self):
                return 2
        scores=Host()
        def topk(x,k,**kwargs):
            self.assertIs(x,scores)
            self.assertEqual(k,2)
            log.append("rank")
            return NS(tolist=lambda:[[3.,1.],[2.,2.]]), NS(tolist=lambda:[[2,1],[3,2]])
        def sample(runner,x,meta):
            self.assertIs(x,scores)
            log.append("call")
            return NS(sampled_token_ids=NS(detach=lambda:NS(cpu=lambda:NS(tolist=lambda:[[2],[3]]))))
        runner=type("Runner",(),{"_sample":sample})
        fake=NS(no_grad=nullcontext,topk=topk,distributed=NS(get_rank=lambda:0),
                npu=NS(current_device=lambda:0))
        modules={"torch":fake,"tw_capture":NS(physical=lambda i:i+2,sha=lambda f:"fake"),
                 "vllm_ascend.worker.model_runner_v1":NS(NPUModelRunner=runner)}
        mod=ModuleType("shadow_observe")
        mod.__file__="mock.py"
        with patch.dict(sys.modules,modules),patch.dict("os.environ",{
            "Q38_OBSERVE":str(self.site.root),"Q38_OBSERVE_LENGTH":"32768"}):
            exec(body,mod.__dict__)
            mod.register()
            r=runner()
            r.input_batch=NS(req_ids=["a","b"],num_computed_tokens_cpu=[0,0])
            r.requests={i:NS(prompt_token_ids=[j]*32768) for j,i in enumerate(["a","b"])}
            r.query_start_loc=NS(np=[0,2,5])
            r._sample(scores,None)
            for cell in runner._sample.__closure__:
                if hasattr(cell.cell_contents,"close"):
                    cell.cell_contents.close()
        self.assertEqual(log,["snapshot","rank","call"])
        packet=json.loads((self.site.root/"sample-0.jsonl").read_bytes().splitlines()[1])
        self.assertEqual(packet["ranking"][0],[mod.digest([2]),mod.digest([1]),2.])
        self.assertEqual(packet["ranking"][1][2],0.)
        self.assertNotIn("logits",packet)


class Evidence(unittest.TestCase):
    def test_steps_bind_batch_and_strict_flags(self):
        rows=[["x",0,7168,0],["y",32768,2,1]]
        selected=shadow.intercepts([[rows[0]],rows,[rows[1]]])
        self.assertEqual(list(selected),[2])
        trace=dict(step=1,inputs=selected[2],origin="native",links=62,returns=127,
                   bits="1"*189,failed=[])
        shadow.coverage([trace],selected)
        for key,bad in {"step":2,"inputs":"x","origin":"candidate","links":61,"returns":126,
                        "bits":"1"*188+"0","failed":[123]}.items():
            with self.assertRaises(ValueError):
                shadow.coverage([{**trace,key:bad}],selected)
        with self.assertRaises(ValueError):
            shadow.coverage([trace],shadow.intercepts([rows[::-1]]))

    def test_logits_bonus_and_rejection_offsets(self):
        token=lambda n:shadow.observed.token_hash([n])
        rows=[["x",32768,2,1],["y",32768,2,1]]
        # First row rejected its draft. Its unused bonus row still occupies index 1.
        rank=[[token(i),token(9),0.25] for i in (0,1,2,3)]
        frame=dict(step=1,rows=rows,ranking=rank)
        first=NS(step=1,slot=0,role="rejected")
        second=NS(step=1,slot=1,role="accepted")
        bonus=NS(step=1,slot=1,role="bonus")
        a={"rows":[dict(ids=[0,2,9,0]*128) for _ in range(34)]}
        b=dict(layout=[rows],rows=[dict(ids=[0,2,3,0]*128) for _ in range(34)],
               events=[[first,second,bonus,first]*128 for _ in range(34)])
        key=shadow.observed.fc.KEYS[2]
        details={key:dict(first_difference=3)}
        report=shadow.sampling(a,b,[frame],{1:"bound"},details)
        self.assertEqual(report["pre_sample_token_rank"],{"first":34*512})
        self.assertEqual(details[key]["A_token_in_shadow"],"second")
        self.assertEqual(details[key]["intercepted_in_prefix"],1)
        rank[3]=[token(4),token(9),0.25]
        self.assertFalse(shadow.sampling(a,b,[frame],{},details)["ranking_aligned"])
        rank.pop()
        with self.assertRaises(ValueError):
            shadow.sampling(a,b,[frame],{},details)


class Witness(unittest.TestCase):
    def streams(self):
        names=["A1","A2","Aobs","ALT","shadow"]
        return {name:[dict(ids=[1]*512,response=str(i),request=i,cached=0,sse=name+str(i))
                      for i in range(34)] for name in names}

    def test_strict_first_token_witness(self):
        runs=self.streams()
        for i in range(2,6):
            runs["ALT"][i]["ids"][489]=2
        for i,name in enumerate(["A2","Aobs","shadow","A2"],2):
            runs[name][i]["ids"][489]=2
        runs["A2"][5]["ids"][488]=9
        runs["Aobs"][5]["ids"][489]=3
        result=witness.analyze(runs)
        self.assertEqual(result["measured_exact_vs_ALT"]["A1"],28)
        self.assertEqual(result["strict_mismatch_count"],4)
        self.assertEqual(result["first_mismatch_witness"],dict(
            unmodified_native=1,native_with_observer_only=1,shadow_only=1,no_witness=1))
        self.assertEqual(result["details"]["request-03"]["first_difference"],490)
        self.assertEqual(result["by_control"]["A2"]["earlier_divergence"],1)
        self.assertEqual(result["by_control"]["Aobs"]["third_choice"],1)
        runs.pop("shadow")
        self.assertEqual(witness.analyze(runs)["first_mismatch_witness"]["no_witness"],2)

    def test_capture_drift_and_duplicate(self):
        for field in ("request","cached"):
            runs=self.streams()
            runs["Aobs"][1][field]=-1
            with self.assertRaises(ValueError):
                witness.analyze(runs)
        runs=self.streams()
        runs["A2"]=runs["A1"]
        with self.assertRaises(ValueError):
            witness.analyze(runs)


if __name__=="__main__":
    unittest.main()
