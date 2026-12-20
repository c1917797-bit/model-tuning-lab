"""Offline tests of the Q64 transport, live guard decision and proof binding."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import guard23_deploy as gen
import stack64_budget22
import test_stack64_deploy22 as fixtures
import test_vtc22
import vtc22_guard as builder


class GuardDeployment(unittest.TestCase):
    def setUp(self):
        case = fixtures.Stack64()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case = case
        self.parent,self.guard = case.new,case.root/"tw22guard"
        self.guard.mkdir()
        (self.guard/"vtc22.py").write_bytes(builder.render(gen.ALLOWED))
        self.output = case.root/"tw23guard64"
        self.args = (self.parent,self.guard,self.output)
        self.doc = gen.deploy(*self.args,True)
        case.new,case.doc = self.output,self.doc

    def test_build_reopen_and_abi(self):
        self.assertEqual(self.doc,gen.deploy(*self.args,False))
        self.assertEqual(self.doc["manifest_sha256"],
                         "8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c")
        src=json.loads((self.parent/gen.MANIFEST).read_bytes())
        changed={k for k,p in self.doc["files"].items() if p!=src["files"][k]}
        self.assertEqual(changed,{"tw_live.py","vtc22.py","vtc22_audit.py"})
        self.assertEqual(self.doc["files"]["vtc22_audit.py"],gen.AUDIT)
        self.assertEqual({k:self.doc["files"][k] for k in gen.SITE},gen.SITE)
        self.assertEqual(len(gen.ALLOWED),25)
        self.assertNotIn((18,896,0,18),gen.ALLOWED)
        self.assertIn((20,896,0,20),gen.ALLOWED)
        with self.assertRaises(FileExistsError):
            gen.deploy(*self.args,True)

    def test_actual_deployed_guard_rejects_step302(self):
        module=fixtures.load(self.output/"vtc22.py")
        with patch.dict(sys.modules,{"vtc22":module}):
            audit=fixtures.load(self.output/"vtc22_audit.py")
            self.assertEqual(audit.PIN,gen.GUARD)
        receiver=SimpleNamespace(prefix="layer")
        for s,p,i,j in [*sorted(gen.ALLOWED),(18,896,0,18),(20,896,896,0)]:
            with self.subTest(shape=(s,p,i,j)):
                m=test_vtc22.metadata(range(i,i+s),range(j,j+p))
                m.num_actual_tokens=s+p
                m.num_spec_decodes=s//2
                group=SimpleNamespace(num_spec=1)
                frame=dict(scheduled=s+p,readbacks=0,invalid=False,reject={},shape=None,plans={},
                           built={id(m):(group,m,*module.indices(m),None)})
                module.prepare(torch,frame,{"layer":m},{"layer":receiver},{0:receiver})
                self.assertEqual(frame["readbacks"],1)
                self.assertEqual(frame["shape"],[s,p,i,j])
                if (s,p,i,j) in gen.ALLOWED:
                    self.assertIn(id(m),frame["plans"])
                    self.assertFalse(frame["reject"])
                else:
                    self.assertFalse(frame["plans"])
                    self.assertEqual(frame["reject"],{id(m):"unverified_shape"})

    def test_original_q64_verify_budget_and_measure_spec(self):
        q=stack64_budget22.budget()
        helpers=Path(gen.__file__).resolve().parents[3]/"sparse-prefix-ascend"/"tools"
        raw,variant,receipt=q.payload(self.output,self.doc["manifest_sha256"],helpers)
        self.assertEqual(variant.replace(q.NEW,q.OLD),raw)
        self.assertEqual((receipt["stage_seconds"],receipt["collect_seconds"]),(2850,2250))
        with self.assertRaisesRegex(ValueError,"manifest"):
            q.payload(self.output,gen.PARENT,helpers)
        for version in (raw,variant):
            with patch.dict(sys.modules),patch.object(sys,"path",list(sys.path)):
                sys.modules.pop("q64_audit",None)
                live=q.launcher(self.output,version,q.VerifyBudget(receipt))
                for mode in ("measure","verify"):
                    self.assertEqual(live.plugin(mode)["plugins"][0]["files"],list(gen.SITE))

    def test_real_staging_and_proof(self):
        owner,plan = self.case.stage("verify")
        result = gen.proof(owner,self.output,self.doc)
        self.assertEqual(result["actual_input_checks"],3*4*189)
        self.assertEqual(result["boundary_checks"],3*4*189)
        self.assertFalse(result["formal"])
        self.assertEqual(plan["plugin_hashes"],gen.SITE)
        measure,_=self.case.stage("measure")
        with self.assertRaises(ValueError):
            gen.proof(measure,self.output,self.doc)
        (owner/"candidate/site/vtc22.py").write_bytes((self.parent/"vtc22.py").read_bytes())
        with self.assertRaisesRegex(ValueError,"drift"):
            gen.proof(owner,self.output,self.doc)

    def test_reject_stale_or_extra_imports(self):
        for path in (self.parent/gen.MANIFEST,self.parent/"q64_audit.py",self.guard/"vtc22.py",
                     self.output/"tw_live.py",self.output/gen.MANIFEST):
            with self.subTest(file=path):
                data=path.read_bytes()
                path.write_bytes(data+b" ")
                with self.assertRaisesRegex(ValueError,"drift"):
                    gen.deploy(*self.args,False)
                path.write_bytes(data)
        with self.assertRaises(ValueError):
            gen.deploy(self.parent,self.guard,self.guard/"inside",True)
        (self.output/"unexpected.py").touch()
        with self.assertRaisesRegex(ValueError,"unexpected import"):
            gen.deploy(*self.args,False)

    def test_cli_build_check_proof(self):
        owner,_ = self.case.stage("verify")
        def command(verb,*extra):
            raw=subprocess.check_output([sys.executable,"-B",gen.__file__,verb,
                                         self.parent,self.guard,self.case.root/"cli",*extra],
                                        cwd=self.case.root)
            return json.loads(raw)
        self.assertEqual(command("build"),self.doc)
        self.assertEqual(command("check"),self.doc)
        self.assertEqual(command("proof","--owner",owner),gen.proof(owner,self.output,self.doc))


if __name__=="__main__":
    unittest.main()
