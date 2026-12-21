"""CPU-only controls for the Q32 projection observer. No service output feedback."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

import q32live28 as m
import test_q32native27 as prior
import test_cross26_order as bundle


def code():
    env={"__file__":"tw_observe.py"}
    exec(m.render("a"*64),env)
    return env


def layout():
    return [[f"{j:064x}",32768,2,1] for j in range(31)]+[["a"*64,32256,512,0]]


def ref(hashes):
    out={k:dict(norm_in=hashes["ba_input"],qkv=hashes["qkv"],z=hashes["z"],ba=hashes["ba"])
         for k in m.SIDES}
    out["A"]["z"]="f"*64
    return out


class CPU(unittest.TestCase):
    def setUp(self):
        self.fx=code()
        self.t=torch.bfloat16
        self.layer=NS(in_proj_qkvz=NS(weight=torch.ones(1,dtype=self.t).expand(4096,5120)),
                      in_proj_ba=NS(weight=torch.ones(1,dtype=self.t).expand(24,5120)))
        self.x=torch.arange(576).to(self.t).view(-1,1).expand(576,5120)
        self.wide=torch.arange(4096).to(self.t).view(1,-1).expand(576,4096)
        self.ba=torch.zeros((576,24),dtype=self.t)
        self.hook=self.fx["_Tail28"](torch,self.layer,62,574)

    def test_padding_and_reference_order(self):
        self.assertIs(self.hook.gemm(lambda *args:self.wide,self.x,
                                     self.layer.in_proj_qkvz.weight),self.wide)
        self.assertIs(self.hook.gemm(lambda **kw:self.ba,input=self.x,
                                     weight=self.layer.in_proj_ba.weight),self.ba)
        z=self.hook.finish()
        self.assertEqual(z["heights"],{"qkvz":576,"ba":576})
        for name,value in (("qkv",self.wide[:,:2560]),("z",self.wide[:,2560:]),
                           ("ba",self.ba),("ba_input",self.x),("qkvz_input",self.x)):
            target=value[62:574].contiguous().view(torch.uint8).numpy().tobytes()
            self.assertEqual(z["hashes"][name],sha256(target).hexdigest())
        self.assertFalse(self.hook.values)

    def test_pointer_and_coverage(self):
        x=torch.ones(1,dtype=self.t)
        self.assertIs(self.hook.gemm(lambda *args:x,self.x,x),x)
        with self.assertRaises(RuntimeError):
            self.hook.finish()
        with self.assertRaises(RuntimeError):
            self.hook.gemm(lambda *args:self.wide,self.x[:573],self.layer.in_proj_qkvz.weight)
        self.hook.gemm(lambda *args:self.wide,self.x,self.layer.in_proj_qkvz.weight)
        with self.assertRaises(RuntimeError):
            self.hook.gemm(lambda *args:self.wide,self.x,self.layer.in_proj_qkvz.weight)

    def test_nonfinite_cannot_pass(self):
        self.ba[62,0]=float("nan")
        self.hook.gemm(lambda *args:self.wide,self.x,self.layer.in_proj_qkvz.weight)
        self.hook.gemm(lambda *args:self.ba,self.x,self.layer.in_proj_ba.weight)
        with self.assertRaises(RuntimeError):
            self.hook.finish()



    def test_native_fx_only_exact_chunk(self):
        import os
        import sys
        import tw_capture
        o=self.layer
        x=self.x
        calls=[]
        def gemm(x,w):
            calls.append(w.data_ptr())
            return self.wide if w.data_ptr()==o.in_proj_qkvz.weight.data_ptr() else self.ba
        ops=NS(unquantized_gemm=NS(default=gemm),all_reduce=NS(default=lambda x:x))
        env=dict(torch=NS(ops=NS(vllm=ops)))
        exec("def run(x,q,b):\n y=torch.ops.vllm.unquantized_gemm.default(x,q)"
             "\n z=torch.ops.vllm.unquantized_gemm.default(x,b)\n return y,z",env)
        class Graph:
            config=dict(force_eager=True)
            fx_forward=staticmethod(env["run"])
            def fx_run_eagerly(self,*args,**kw):
                return self.fx_forward(*args,**kw)
        class Runner:
            input_batch=NS(req_ids=["target"],num_computed_tokens_cpu=[100])
            query_start_loc=NS(np=[0,512,576])
            requests={"target":NS(prompt_token_ids=list(range(32768)))}
            model=NS(model=NS(layers=[NS(linear_attn=o)]*64))
            def _model_forward(self):
                return Graph().fx_run_eagerly(x,o.in_proj_qkvz.weight,o.in_proj_ba.weight)
        old=Graph.fx_run_eagerly
        fake=dict(vllm=NS(),vllm_ascend=NS())
        fake["npugraph_ex._acl_concrete_graph.acl_graph"]=NS(AclGraph=Graph)
        fake["vllm.distributed"]=NS(get_tp_group=lambda:NS(rank_in_group=1,world_size=4))
        fake["vllm_ascend.worker.model_runner_v1"]=NS(NPUModelRunner=Runner)
        with tempfile.TemporaryDirectory() as tmp:
            module=dict(__file__=m.__file__)
            prompt=m.OBS.token_hash(Runner.requests["target"].prompt_token_ids)
            exec(m.render(prompt),module)
            module["_before28"]=lambda:None
            env=dict(Q38_OBSERVE=tmp+"/trace",Q38_OBSERVE_LENGTH="32768",Q38_WAVE="yes",
                     HCCL_DETERMINISTIC="true",Q38_WEAVE_DIR="")
            npu=NS(current_device=lambda:1,is_current_stream_capturing=lambda:False)
            with patch.dict(sys.modules,fake),patch.dict(os.environ,env),patch.object(
                    torch,"npu",npu,create=True),patch.object(tw_capture,"physical",return_value=3):
                module["register"]()
                first=Runner()._model_forward()
                report=Path(tmp)/"q38_tail28"/"rank-1.json"
                self.assertFalse(report.exists())
                Runner.input_batch.num_computed_tokens_cpu[0]=32256
                stat=Path.stat
                def mode(p,*a,**kw):
                    # Windows temporary directories do not expose POSIX permission bits.
                    if os.name=="nt" and p.name=="q38_tail28":
                        return NS(st_mode=0o40700)
                    return stat(p,*a,**kw)
                with patch.object(Path,"stat",mode):
                    result=Runner()._model_forward()
                self.assertIs(first[0],result[0])
                self.assertIs(first[1],result[1])
                self.assertIs(Graph.fx_run_eagerly,old)
                self.assertEqual(len(calls),4)
                row=json.loads(report.read_bytes())
                self.assertEqual(row["heights"],{"ba":576,"qkvz":576})
                self.assertEqual(row["total"],512)
                self.assertEqual(row["header"]["physical"],3)
                self.assertEqual(row["layout"],module["_fingerprint28"]([[prompt,32256,512]]))


class Check(unittest.TestCase):
    def setUp(self):
        self.rows=layout()
        self.head=dict(rank=0,pid=11,length=32768,physical=2,source="b"*64,logical=0)
        self.hashes={k:"c"*64 for k in ("qkvz_input","ba_input","ba","qkv","z")}
        self.block=dict(step=1,slot=31,begin_row=62,total=574,q=512,start=32256)
        self.wire=dict(header=self.head,layer=0,heights=dict(qkvz=576,ba=576),
                       layout=code()["_fingerprint28"]([r[:3] for r in self.rows]),
                       total=574,start=32256,row=62,count=512,slot=31,hashes=self.hashes)

    def one(self,**changes):
        return m.validate(dict(self.wire,**changes),self.head,self.block,self.rows,ref(self.hashes))

    def test_wrong_endpoint_cannot_pass(self):
        out=self.one()
        self.assertTrue(all(out["C"].values()))
        self.assertFalse(out["A"]["z"])
        out=self.one(hashes=dict(self.hashes,qkv="d"*64))
        self.assertFalse(out["C"]["qkv"])

    def test_scope_and_drift(self):
        for d in (dict(layer=1),dict(count=511),dict(row=63),dict(slot=30),
                  dict(header=dict(self.head,pid=12)),dict(layout="f"*64),
                  dict(heights=dict(qkvz=573,ba=576)),dict(heights=dict(qkvz=574,ba=8070)),
                  dict(hashes=dict(self.hashes,z="bad"))):
            with self.assertRaises(ValueError):
                self.one(**d)

    def test_four_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"Aobs"
            directory=root/"q38_tail28"
            sampler=root/"q38_observe"
            directory.mkdir(parents=True)
            sampler.mkdir()
            pins={}
            for i in range(4):
                head=dict(self.head,pid=11+i,logical=i,rank=i,physical=i+2)
                path=sampler/f"sample-{i}.jsonl"
                path.write_text(json.dumps(head)+"\n")
                pins[path.name]=m.digest(path)
                path=directory/f"rank-{i}.json"
                path.write_text(json.dumps(dict(self.wire,header=head)))
            ctx=NS(prompt="a"*64,rendered={"tw_observe.py":self.head["source"]})
            arm=dict(layout=[self.rows],summary=dict(trace_sha256=pins))
            with patch.object(m.geom,"blocks",return_value=dict(blocks=[self.block])):
                def read():
                    return m.live(ctx,arm,root.parent,[ref(self.hashes)]*4,"C")
                live=read()
                self.assertEqual(live["padding"],{"ba":2,"qkvz":2})
                self.assertEqual(live["endpoint"],dict(A=False,C=True))
                path.write_text(json.dumps(dict(self.wire,header=head,heights=dict(qkvz=577,ba=576))))
                with self.assertRaisesRegex(ValueError,"rank height"):
                    read()
                path.unlink()
                with self.assertRaisesRegex(ValueError,"inventory"):
                    read()


class Launch(unittest.TestCase):
    def setUp(self):
        prior.Launch.setUp(self)

    def configured(self,side):
        keys=self.keys if side=="A" else self.keys[:2]+self.keys[:1:-1]
        ctx=prior.Launch.configured(self,keys)
        return m.install(ctx,NS(rendered=self.pins),side)

    def test_a_plan(self):
        ctx=self.configured("A")
        plan,tree=m.expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        self.assertEqual(plan["plugin_env"]["VLLM_PLUGINS"],"ascend,q38_observe,q38_wave")
        self.assertEqual(plan["launcher_sha"],m.digest(m.__file__))
        self.assertEqual(ctx.binding["source_order"],"A")
        self.assertEqual(plan["plugin_hashes"]["tw_observe.py"],m.sha(m.render(ctx.prompt)))
        with self.assertRaises(ValueError):
            m.expected(ctx,Path("/plan/Bobs"),"Bobs",1)

    def test_c_plan(self):
        ctx=self.configured("C")
        root=ctx.scope/"live"/"Aobs"
        root.mkdir(parents=True)
        plan,tree=m.expected(ctx,root,"Aobs",1)
        env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
        self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
        self.assertEqual(ctx.binding["source_order"],"C")
        self.assertFalse(plan["free_admission"])
        self.assertEqual(ctx.keys,self.keys[:2]+self.keys[:1:-1])
        self.assertFalse(any(k.startswith("Q38_WEAVE") for k in env))
        m.base.q64.check_site(root,tree)

    def test_native_service_binding(self):
        ctx=self.configured("A")
        def stage(ctx,role,ordered):
            root=ctx.scope/"replay"/role
            root.mkdir(parents=True)
            plan,tree=m.expected(ctx,root,role,1)
            env,pins=ctx.mp.stage(ctx.h,root,plan["spec"])
            self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
            m.base.q64.check_site(root,tree)
            bundle.old.emit(root/"ENTRY_PLAN.json",plan)
            return root
        site=NS(stage=stage,enqueue=bundle.old.admission)
        owner,pin=bundle.launcher.Launch.observed_files(site,ctx,"Aobs",True)
        root=owner/"Aobs"
        for k in m.OBS.fc.KEYS[1:]:
            path=root/"client"/k
            wire=path/"response.sse"
            wire.write_bytes(wire.read_bytes().replace(b'"cached_tokens": 0',b'"cached_tokens": 16128'))
            receipt=path/"receipt.json"
            receipt.write_text(json.dumps(dict(m.s.read(receipt),sse_sha256=m.digest(wire))))
        with patch.dict(m.OBS.fc.INPUTS,{m.s.Q32:("input",pin,16128)}):
            arm=m.inspect(ctx,owner)
            self.assertEqual(arm["first"],ctx.keys[2:])
            self.assertEqual(arm["dispatched"],arm["first"])
            self.assertEqual(arm["summary"]["matched_http_tokens"],34*512)


if __name__=="__main__":
    unittest.main()
