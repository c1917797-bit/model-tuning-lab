"""CPU-only launcher, worker receipt and audit checks. No torch installation needed."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import lean_variant as gen


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


# Exercise the original staging code, real generated plugin registration, probe
# sizing and rank receipts with a CPU stub in place of hardware and execution.
STUB = r"""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace as NS
import mp_run, q64_live as q
mode, restore, count, root = sys.argv[1:]
verify = mode == "verify"
root = Path(root)
spec = q.plugin(mode)
assert spec["plugins"][0]["files"] == q.FILES
h = NS(check=q.check, BASE="ascend", EXEC=root, sha=q.digest)
env, pins = mp_run.stage(h,root,spec)
assert set(pins)==set(q.FILES) and len(pins)==4
(root/"ENTRY_PLAN.json").write_text(json.dumps(dict(spec=spec, plugin_hashes=pins,
    baseline="ppas-q32-A-probe02.zpMY6PPS",simultaneous=True)))
os.environ.update(env,HCCL_DETERMINISTIC="true")
sys.path.insert(0,env["PYTHONPATH"])
import tw_live as tw
assert tw.flow.RESTORE == restore and tw.flow.reference.__name__ == "tw_stream"
assert Path(tw.__file__).parent == root/"site"
tw.version = lambda name:"0.30.0"
tw.physical = lambda r:r+2
tw.table = lambda layers:None
tw.flow.indices = lambda *a:None

class Block:
    def __init__(self,*args):
        self.done = range(63)
        self.flags = [True]*189
    def run(self,graph,original):
        return original()

tw.Block = Block
sys.modules["npugraph_ex._acl_concrete_graph.acl_graph"] = NS(AclGraph=object)
for rank in range(4):
    sizes = []
    quiet = lambda:None
    class Runner:
        max_num_tokens = 8192
        device = "cpu"
        input_batch = NS(req_ids=[1,2],num_computed_tokens_cpu=[0,5],num_prompt_tokens=[7182,4])
        query_start_loc = NS(np=[0,7182,7184])
        model = NS(model=NS(layers=[]))
        def _model_forward(self):
            return 42
        def profile_run(self):
            return 13

    npu = NS(current_device=lambda:rank,is_current_stream_capturing=lambda:False,
             synchronize=quiet,empty_cache=quiet,memory_allocated=quiet,memory_reserved=quiet,Stream=object)
    sys.modules["torch"] = NS(npu=npu,uint8=1,int32=2,empty=lambda size,**kw:sizes.append(size),
        stack=lambda flags:NS(tolist=lambda:flags),tensor=lambda vals,**kw:NS(item=lambda:vals[0]),
        distributed=NS(all_reduce=lambda *a,**kw:None))
    sys.modules["vllm.distributed"] = NS(get_tp_group=lambda:NS(rank_in_group=rank,world_size=4,device_group=None))
    sys.modules["vllm_ascend.worker.model_runner_v1"] = NS(NPUModelRunner=Runner)
    tw.register()
    r = Runner()
    assert r.profile_run()==13 and sizes==[8064*5120*2*int(count)]
    for i in range(70):
        assert r._model_forward()==42
    # The mock runs all four ranks on this CPU. Give each a distinct pid
    # so the original duplicate-worker guards can still execute.
    trace = root/"q38_weave"/f"rank-{rank}.jsonl"
    rows = trace.read_text().splitlines()
    head = json.loads(rows[0])
    head["pid"] += rank
    trace.write_text("\n".join([json.dumps(head),*rows[1:]])+"\n")
"""


class LeanVariant(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.out = self.tmp/"variant"
        self.env = os.environ.copy()
        self.env.pop("Q38_TW_RESTORE",None)

    def render(self, restore="copy", buffers=1, verify_buffers=16):
        return gen.render(gen.HERE,gen.HERE/"tw_lean.py",restore,buffers,verify_buffers)

    def test_cli_build_and_recheck(self):
        args = ["--output",str(self.out),"--restore","copy","--buffers","1"]
        def command(verb):
            return subprocess.run([sys.executable,"-B",str(gen.HERE/"lean_variant.py"),verb,*args],
                                  cwd=self.tmp,env=self.env,capture_output=True,text=True)
        a,b = command("build"),command("check")
        self.assertEqual(a.returncode,0,a.stderr)
        self.assertEqual(b.returncode,0,b.stderr)
        self.assertEqual(a.stdout,b.stdout)
        info = json.loads(a.stdout)
        self.assertEqual(info["base"],gen.BASE)
        self.assertEqual(info["manifest_sha256"],gen.digest((self.out/gen.MANIFEST).read_bytes()))
        for name in ("tw_stream.py","tw_capture.py","mp_run.py","audit_mix.py"):
            self.assertEqual(info["files"][name],gen.PINS[name])
        self.assertNotEqual(command("build").returncode,0)
        (self.out/"unrelated.json").write_text("{}")
        self.assertEqual(command("check").returncode,0)
        (self.out/"other.py").write_text("# unexpected")
        self.assertNotEqual(command("check").returncode,0)
        (self.out/"other.py").unlink()
        (self.out/"tw_lean.py").write_text("RESTORE = 'select'")
        self.assertNotEqual(command("check").returncode,0)

    def test_invalid_args_and_inputs(self):
        for opts in (("bad",1,16),("copy",0,16),("select",1,-1),("select",True,16)):
            with self.assertRaises(ValueError):
                self.render(*opts)
        for name in [*gen.PINS,"tw_lean.py"]:
            src = gen.HERE/name
            if not src.is_file():
                src = gen.HERE.parent/"mixed_q38_20261218"/name
            (self.tmp/name).write_bytes(src.read_bytes().replace(b"\r\n",b"\n").replace(b"\n",b"\r\n"))
        def render():
            return gen.render(self.tmp,self.tmp/"tw_lean.py","copy",1)
        self.assertEqual(render(),self.render())
        for name in [*gen.PINS,"tw_lean.py"]:
            path = self.tmp/name
            old = path.read_bytes()
            path.write_bytes(old+b"\n")
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"source drift"):
                render()
            path.write_bytes(old)

    def test_environment_cannot_choose_restore(self):
        gen.materialize(self.out,self.render(),True)
        for value in ("copy","select",""):
            p = subprocess.run([sys.executable,"-B","-c","import tw_live"],cwd=self.out,
                               env=dict(self.env,Q38_TW_RESTORE=value),text=True,capture_output=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn("unapproved restore environment override",p.stderr)

    def test_rank_audits(self):
        for restore,buffers,v_buffers in (("copy",1,16),("select",6,15)):
            code = self.tmp/restore
            gen.materialize(code,self.render(restore,buffers,v_buffers),True)
            a32 = load(code/"audit_live.py")
            a64 = load(code/"q64_audit.py")
            for mode in ("verify","measure"):
                verify = mode=="verify"
                stage = self.tmp/(restore+"-"+mode)
                root = stage/"candidate"
                root.mkdir(parents=True)
                p = subprocess.run([sys.executable,"-B","-c",STUB,mode,restore,
                                    str(v_buffers if verify else buffers),str(root)],
                                   env=self.env,cwd=code,text=True,capture_output=True)
                self.assertEqual(p.returncode,0,p.stderr)
                (stage/"exit_code").write_text("0")
                (root/"cleanup.json").write_text('{"server_exit":0}')
                (root/"server.stdout").write_text("".join(
                    f"Iteration({i}): 1 context requests, 7182 context tokens, 1 generation requests, "
                    "2 generation tokens, iteration elapsed time: 12.2 ms\n" for i in range(1,71)))
                (root/"server.stderr").write_text("")
                report = dict(plugins=["q38_weave"],graph_logs_present=True,
                              formal_comparison=False,measured_exact=20)
                pins = json.loads((root/"ENTRY_PLAN.json").read_bytes())["plugin_hashes"]
                def check32():
                    return a32.inspect(stage,report)
                def check64():
                    return a64.inspect_workers(root,pins,[7184]*70,mode)
                checks = 4*70*63*3 if verify else 0
                self.assertEqual(check32()["boundary_checks"],checks)
                self.assertEqual(check64()["same_input_boundary_checks"],checks)
                trace = root/"q38_weave"/"rank-3.jsonl"
                lines = trace.read_text().splitlines()
                mutations = [(0,k,"wrong") for k in ("source","core","capture","reference","restore","buffers")]
                if verify:
                    mutations.extend([(70,"failed",[1]),(70,"checks",188)])
                for pos,key,value in mutations:
                    altered = lines.copy()
                    altered[pos] = json.dumps(dict(json.loads(lines[pos]),**{key:value}))
                    trace.write_text("\n".join(altered)+"\n")
                    for check in (check32,check64):
                        with self.subTest(mode=mode,key=key,audit=check.__name__),self.assertRaises(ValueError):
                            check()


if __name__=="__main__":
    unittest.main()
