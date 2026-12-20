"""Offline observer tests. No host paths, accelerator, model or prompt data needed."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import probe23 as p
import probe23_fx as fx
import test_stack_order22 as ordered
import test_launch22 as launcher
from test_launch22 import emit
import torch


class TestProjection(unittest.TestCase):
    def test_native_pointer_and_nonfinite(self):
        r=dict(row=1)
        w=torch.ones(2,dtype=torch.bfloat16)
        x=torch.zeros((2,1536),dtype=torch.bfloat16)
        y=torch.zeros((2,5120),dtype=torch.bfloat16)
        f=fx._Frame23(torch,w.data_ptr(),[r],2,"tp")
        self.assertIs(f.gemm(lambda *_:y,x,w),y)
        with self.assertRaises(RuntimeError):
            f.reduce(lambda a,g:a,y.clone(),"tp")
        self.assertIs(f.reduce(lambda a,g:a,y,"tp"),y)
        f.finish(False)
        self.assertEqual(r["before"],r["after"])
        self.assertNotEqual(r["input"],r["before"])
        f=fx._Frame23(torch,w.data_ptr(),[dict(row=1)],2,"tp")
        f.gemm(lambda *_:y,x,w)
        y[1,0]=float("nan")
        f.reduce(lambda a,g:a,y,"tp")
        with self.assertRaisesRegex(RuntimeError,"nonfinite"):
            f.finish(False)

    def test_three_pieces_read_before_inplace(self):
        # Exercise the exact signed deployed three-piece compute with the full
        # input, projection and row extents. MLP and operator math are stubs.
        import test_stack64_deploy22 as build
        from test_weave import CPU
        import sys
        case=build.Stack64()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        flow=build.load(case.new/"tw_lean.py")
        flow.RESTORE="select"
        n,k=7170,2304
        order=flow.indices(torch,"cpu",n,k)
        x=(torch.arange(n)%64).bfloat16()[:,None].expand(n,1536)
        w=torch.zeros(1,dtype=torch.bfloat16)
        d=dict(wo=w,x=x,packed_in=False,packed_out=True,res=x[:,:1],
               w1=None,w2=None,wd=torch.ones_like(w),wup=torch.ones_like(w),wq=torch.ones_like(w))
        queries=[dict(row=i) for i in (0,1,213,383,384,655,3219,7169)]
        f=fx._Frame23(torch,w.data_ptr(),queries,n,"tp")
        cpu=CPU(d)
        calls=[]
        def local(a,weight):
            return a[:,0:1].expand(len(a),5120).clone() if weight is w else a.clone()
        cpu.torch.nn.functional.linear=local
        cpu.torch.ops.npu.npu_swiglu=lambda y:y
        def reductions(a):
            self.assertIs(cpu.active,cpu.comm)
            calls.append(1)
            return a.add_(1)
        norm=lambda y,r,weight:(y[:,:1].contiguous(),r.contiguous())
        def compute():
            return flow.compute(cpu.torch,d,reductions,norm,order,k,cpu.comm)
        original=flow.compute
        with patch.dict(sys.modules,{"tw_lean":flow}):
            out=f.invoke(compute,True)
            self.assertIs(flow.compute,original)
        self.assertEqual(len(calls),6)
        self.assertTrue(torch.equal(out["q"],x[:,:1]+2))
        f.finish(True)
        for sample in queries:
            i=sample["row"]
            y=local(x[i:i+1],w)
            self.assertEqual(sample["before"],p.sha(y.view(torch.uint8).numpy().tobytes()))
            self.assertEqual(sample["after"],p.sha((y+1).view(torch.uint8).numpy().tobytes()))
            self.assertEqual(sample["input"],p.sha(x[i].contiguous().view(torch.uint8).numpy().tobytes()))

    def test_scoped_native_fx(self):
        import sys
        w=torch.zeros(1,dtype=torch.bfloat16)
        data=torch.ones((3,1536),dtype=torch.bfloat16)
        y=torch.ones((3,5120),dtype=torch.bfloat16)
        x=dict(row=2)
        def reduce(a,group):
            return a.add_(1)
        ops=NS(unquantized_gemm=NS(default=lambda x,w:y),all_reduce=NS(default=reduce))
        ns=dict(torch=NS(ops=NS(vllm=ops)))
        exec("def run(x,w):\n y=torch.ops.vllm.unquantized_gemm.default(x,w)"
             "\n return torch.ops.vllm.all_reduce.default(y,'tp')",ns)
        class Graph:
            config=dict(force_eager=True)
            fx_forward=staticmethod(ns["run"])
            def fx_run_eagerly(self,*args,**kw):
                return self.fx_forward(*args,**kw)
        t=NS(npu=NS(is_current_stream_capturing=lambda:False),bfloat16=torch.bfloat16,
             uint8=torch.uint8,isfinite=torch.isfinite)
        f=fx._Frame23(t,w.data_ptr(),[x],3,"tp")
        before=Graph.fx_run_eagerly
        module="npugraph_ex._acl_concrete_graph.acl_graph"
        with patch.dict(sys.modules,{module:NS(AclGraph=Graph)}):
            result=f.invoke(lambda:Graph().fx_run_eagerly(data,w),False)
        self.assertIs(Graph.fx_run_eagerly,before)
        self.assertIs(result,y)
        f.finish(False)
        self.assertNotEqual(x["before"],x["after"])
        self.assertEqual(x["after"],p.sha(result[2].view(torch.uint8).numpy().tobytes()))

    def test_positions_and_shard_map(self):
        import tri21_flow
        import tw_stream
        module=dict(reference=tw_stream)
        exec(tri21_flow.LAYOUT,module)
        for n in (7170,7184,7314,7722,8064):
            k=tri21_flow.width(n)
            seq,inv=module["permutations"](n,k)
            for i,(piece,offset,length) in p.inverse(n).items():
                self.assertEqual(inv[i],piece*k+offset)
                self.assertEqual(seq[piece*k+offset],i)
                self.assertLess(offset,length)
        rows=[["x",65536,2,1],["x2",65408,128,0],["y",0,7167,0]]
        _,meta,events=p.targets([rows],True)[0]
        self.assertFalse(meta["split"])
        rows[2][2]=7168
        rows.insert(0,["z",65536,2,1])
        _,meta,events=p.targets([rows],True)[0]
        self.assertTrue(meta["split"])
        self.assertEqual([r["row"] for r in events],[4,131,132,7299])
        self.assertEqual([r["pos"] for r in events],[65408,65535,0,7167])


class TestLaunch(unittest.TestCase):
    def setUp(self):
        case=ordered.Replay()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.root=case.root
        self.ctx=case.context(65536)
        p.stage(self.ctx,case.deploy)
        ordered.prior(self.ctx)
        self.assertEqual(p.digest(p.wrapper.__file__),p.WRAPPER)
        self.assertEqual(p.digest(p.free.first.__file__),p.free.PROBE)

    def stage(self,ctx,role,ordered):
        folder=self.root/("mock-"+role)/role
        folder.mkdir(parents=True)
        plan,tree=p.expected(ctx,folder,role,1)
        env,pins=ctx.mp.stage(ctx.h,folder,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        self.assertNotIn("q38_wave",env["VLLM_PLUGINS"])
        self.assertEqual("q38_weave" in env["VLLM_PLUGINS"],role=="Bobs")
        self.assertEqual(len(pins),6 if role=="Bobs" else 2)
        p.base.q64.check_site(folder,tree)
        emit(folder/"ENTRY_PLAN.json",[plan])
        return folder

    def observed(self,role):
        owner,pin=launcher.Launch.observed_files(self,self.ctx,role)
        root=owner/role
        candidate=role=="Bobs"
        if candidate:
            ordered.direct(root/"q38_weave",False)
        directory=root/"q38_projection23"
        directory.mkdir()
        for rank in range(4):
            samp=root/"q38_observe"/f"sample-{rank}.jsonl"
            head,*rows=[json.loads(line) for line in samp.read_bytes().splitlines()]
            header=dict(head,schema=fx.SCHEMA23,candidate=candidate,anchors=list(fx.ANCHORS23),
                        layer=0)
            events=[header]
            for step,meta,items in p.targets([r["rows"] for r in rows],candidate):
                for item in items:
                    item.setdefault("length",meta["rows"])
                    item.update(input=str(rank)*64,before="a"*64,
                                after=("b" if candidate and item["pos"]==65535 else "a")*64)
                events.append(dict(meta,samples=items))
            emit(directory/f"rank-{rank}.jsonl",events)
        with patch.dict(p.free.obs.fc.INPUTS,{65536:("input",pin,0)}):
            return p.inspect(self.ctx,owner,role),owner,pin

    def test_sse_and_projection_join(self):
        a,_,_=self.observed("Aobs")
        b,owner,pin=self.observed("Bobs")
        result=p.compare(a,b)
        self.assertEqual(result["full"]["measured_exact"],31)
        self.assertEqual(result["initial"]["first_mismatch_keys"],["request-04"])
        self.assertEqual(result["projection"]["final_row_counts"],dict(all_reduce=32))
        self.assertEqual(result["projection"]["measured_anchor_counts"],dict(equal=352,all_reduce=32))
        self.assertEqual(result["projection"]["details"]["request-04"]["first_sampled_difference"],65535)
        self.assertEqual(b[0]["summary"]["vtc22"]["direct_calls"],192)
        path=owner/"Bobs/q38_projection23/rank-3.jsonl"
        initial=path.read_bytes()
        for old,new in ((b'"after":"' + b'b'*64,b'"after":"' + b'c'*64),
                        (b'"local":0',b'"local":1'),(b'"pid":8703',b'"pid":8700')):
            self.assertIn(old,initial)
            path.write_bytes(initial.replace(old,new,1))
            with self.assertRaises(ValueError):
                p.projection(owner/"Bobs",b[0],b[1])


if __name__=="__main__":
    unittest.main()
