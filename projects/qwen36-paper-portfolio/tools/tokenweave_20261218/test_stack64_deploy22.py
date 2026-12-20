"""Offline Q64 transport, binding and verification regressions for stack22."""
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import alt_deploy
import lean_depth
import lean_variant
import stack64_deploy22 as gen
import tri21_deploy


def load(path):
    spec = spec_from_file_location(path.stem,path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(path,*rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")


class Stack64(unittest.TestCase):
    def setUp(self):
        for p in (patch.dict(sys.modules),patch.object(sys,"dont_write_bytecode",True)):
            p.start()
            self.addCleanup(p.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        depth,alt,self.parent,self.new = [self.root/n for n in ("d","a","tw21tl","tw22stack64")]
        src = Path(gen.__file__).resolve().parent
        files = lean_depth.render(src,src/"tw_lean.py",6,6)
        lean_variant.materialize(depth,files,True)
        alt_deploy.deploy(depth,alt,True)
        tri21_deploy.deploy(alt,self.parent,True)
        self.doc = gen.deploy(self.parent,self.new,True)

    def test_exact_parent_and_abi_extension(self):
        self.assertEqual(self.doc,gen.deploy(self.parent,self.new,False))
        self.assertEqual(self.doc["stack22_parent"],gen.Q32)
        self.assertEqual(self.doc["manifest_sha256"],
                         "bc29b8d5f1f6aa7289caff9b97c73b444a6da08bb077d601f4cdee16c6332873")
        short = gen.stack.render(self.parent)
        long = gen.stack.alt.render(self.parent)
        self.assertEqual(set(short)|set(gen.Q64),{p.name for p in self.new.iterdir()})
        for name,data in short.items():
            if name!=gen.MANIFEST:
                self.assertEqual((self.new/name).read_bytes(),data)
        for name,pin in gen.Q64.items():
            data = (self.new/name).read_bytes()
            self.assertEqual(gen.sha(data),pin)
            self.assertEqual(gen.edit(data,json.dumps(gen.SITE),json.dumps(gen.TW)),long[name])
        for branch,key in ((short,"tw_live.py"),(short,"vtc22.py"),(long,"q64_audit.py"),
                           (short,gen.MANIFEST),(long,gen.MANIFEST)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                altered = dict(branch)
                altered[key] += b" "
                gen.compose(altered,long) if branch is short else gen.compose(short,altered)
        with self.assertRaises(FileExistsError):
            gen.deploy(self.parent,self.new,True)
        (self.new/"q64_live.py").write_bytes(long["q64_live.py"])
        with self.assertRaisesRegex(ValueError,"drift"):
            gen.deploy(self.parent,self.new,False)

    def stage(self,mode):
        owner = self.root/mode
        root = owner/"candidate"
        root.mkdir(parents=True)
        sys.modules["q64_audit"] = audit = load(self.new/"q64_audit.py")
        live = load(self.new/"q64_live.py")
        mp = load(self.new/"mp_run.py")
        spec = live.plugin(mode)
        self.assertEqual(spec["plugins"][0]["files"],gen.SITE)
        helper = SimpleNamespace(check=audit.check,BASE="ascend",EXEC=self.root,sha=audit.digest)
        env,pins = mp.stage(helper,root,spec)
        self.assertEqual(env["VLLM_PLUGINS"],"ascend,q38_weave")
        self.assertEqual(pins,{k:self.doc["files"][k] for k in gen.SITE})
        plan = dict(arm="B",spec=spec,plugin_hashes=pins,simultaneous=True,baseline=audit.BASELINE,
                    formal_comparison=False,verification=None,input_override=[32768,65536],
                    mp_sha=live.MP,launcher_sha=audit.digest(self.new/"q64_live.py"),
                    auditor_sha=audit.digest(self.new/"q64_audit.py"))
        emit(owner/"exit_code",0)
        emit(root/"ENTRY_PLAN.json",plan)
        verify = mode=="verify"
        hits = [7184,7488,7722]
        for rank in range(4):
            head = dict(rank=rank,physical=rank+2,verify=verify,pid=200+rank,buffers=6,restore="select",
                        source=pins["tw_live.py"],core=pins["tw_lean.py"],
                        reference=pins["tw_stream.py"],capture=pins["tw_capture.py"])
            events = [head]
            for i,n in enumerate(hits if verify else hits[:1],1):
                row = dict(step=i,n=n,k=((n+576)//1152)*384,calls=63)
                if verify:
                    row.update(checks=189,failed=[],input_checks=189,input_failed=[])
                events.append(row)
            emit(root/"q38_weave"/f"rank-{rank}.jsonl",*events)
        receipt = audit.inspect_workers(root,pins,hits,mode)
        expected = 4*len(hits)*189 if verify else 0
        self.assertEqual(receipt["same_input_boundary_checks"],expected)
        with self.assertRaises(ValueError):
            audit.inspect_workers(root,{k:pins[k] for k in gen.TW},hits,mode)
        return owner,plan

    def test_verified_owner_and_rejections(self):
        owner,plan = self.stage("verify")
        result = gen.proof(owner,self.new,self.doc)
        self.assertEqual(result,gen.stack.alt.proof(owner,self.new,self.doc))
        self.assertEqual(result["actual_input_checks"],3*4*189)
        self.assertEqual(result["boundary_checks"],3*4*189)
        dest = owner/"candidate"/"ENTRY_PLAN.json"
        for key,bad in (("baseline","ppas-q32-A-probe02.zpMY6PPS"),("verification",{}),
                        ("launcher_sha","stale"),("auditor_sha","wrong"),("mp_sha","changed"),
                        ("formal_comparison",True),("input_override",[32768,32768])):
            emit(dest,dict(plan,**{key:bad}))
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"Q64"):
                gen.proof(owner,self.new,self.doc)
        emit(dest,plan)
        trace = owner/"candidate"/"q38_weave"/"rank-3.jsonl"
        events = [json.loads(x) for x in trace.read_bytes().splitlines()]
        for key,value in (("k",3600),("input_failed",[1]),("input_checks",188),("failed",[5])):
            emit(trace,*events[:-1],dict(events[-1],**{key:value}))
            with self.subTest(key=key),self.assertRaises(ValueError):
                gen.proof(owner,self.new,self.doc)
        measure,_ = self.stage("measure")
        with self.assertRaises(ValueError):
            gen.proof(measure,self.new,self.doc)

    def test_commands(self):
        owner,_ = self.stage("verify")
        def command(verb,*extra):
            raw = subprocess.check_output([sys.executable,"-B",gen.__file__,verb,
                                           self.parent,self.root/"second",*extra],cwd=self.root)
            return json.loads(raw)
        self.assertEqual(command("build"),self.doc)
        self.assertEqual(command("check"),self.doc)
        self.assertEqual(command("proof","--owner",owner),gen.proof(owner,self.new,self.doc))


if __name__=="__main__":
    unittest.main()
