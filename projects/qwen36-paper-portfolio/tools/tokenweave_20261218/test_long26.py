"""CPU tests for the five-file Q64 C deployment and guarded worker receipts."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import long26 as m
import stack64_budget22
import test_guard23_coverage as coverage_fixture
import test_guard23_deploy as builder_fixture
from test_vtc22_audit import emit
from vtc22_coverage import rows,blob

EXPECTED="ec9fd3e353f3df67153688dd924b458535c989542014aec34e1cfb3ec4f4e67e"


class Deployment(unittest.TestCase):
    def setUp(self):
        old=builder_fixture.GuardDeployment()
        old.setUp()
        self.addCleanup(old.doCleanups)
        self.old=old
        self.case=old.case
        self.parent=old.output
        self.target=old.case.root/"tw26c64"
        self.doc=m.deploy(self.parent,self.target,True)
        self.case.new,self.case.doc=self.target,self.doc

    def test_change_only_projection_and_budget(self):
        self.assertEqual(self.doc["manifest_sha256"],EXPECTED)
        self.assertEqual(self.doc,m.deploy(self.parent,self.target,False))
        changed={k for k,d in self.doc["files"].items() if d!=self.old.doc["files"][k]}
        self.assertEqual(changed,{"tw_lean.py"})
        self.assertEqual(self.doc["files"]["tw_lean.py"],m.LEAN)
        self.assertEqual(self.doc["files"]["vtc22.py"],m.guard.GUARD)
        self.assertEqual(self.doc["guard23_shapes"],[list(x) for x in sorted(m.guard.ALLOWED)])
        self.assertEqual(len(self.doc["guard23_shapes"]),25)
        b=stack64_budget22.budget()
        helpers=Path(m.__file__).resolve().parents[3]/"sparse-prefix-ascend"/"tools"
        raw,adapted,rec=b.payload(self.target,EXPECTED,helpers)
        self.assertEqual(adapted.replace(b.NEW,b.OLD),raw)
        self.assertEqual((rec["stage_seconds"],rec["collect_seconds"]),(2850,2250))
        with self.assertRaises(ValueError):
            b.payload(self.target,m.PARENT,helpers)
        for src in (raw,adapted):
            with patch.dict(sys.modules),patch.object(sys,"path",list(sys.path)):
                sys.modules.pop("q64_audit",None)
                live=b.launcher(self.target,src,b.VerifyBudget(rec))
                for mode in ("measure","verify"):
                    self.assertEqual(live.plugin(mode)["plugins"][0]["files"],list(m.SITE))

    def test_cli_and_proof(self):
        owner,plan=self.case.stage("verify")
        self.assertEqual(plan["plugin_hashes"],m.SITE)
        def run(action,*args):
            cmd=[sys.executable,"-B",m.__file__,action,self.parent,self.case.root/"cli",*args]
            return json.loads(subprocess.check_output(cmd,cwd=self.case.root))
        self.assertEqual(run("build"),self.doc)
        self.assertEqual(run("check"),self.doc)
        actual=m.proof(owner,self.target,self.doc)
        self.assertEqual(actual,run("proof","--owner",owner))
        self.assertEqual(actual["actual_input_checks"],3*189*4)
        self.assertEqual(actual["boundary_checks"],3*189*4)
        measure,_=self.case.stage("measure")
        with self.assertRaises(ValueError):
            m.proof(measure,self.target,self.doc)
        (owner/"candidate/site/tw_lean.py").write_bytes(blob(self.parent/"tw_lean.py"))
        with self.assertRaises(ValueError):
            m.proof(owner,self.target,self.doc)

    def test_pre_guard_and_drift_rejected(self):
        with self.assertRaisesRegex(ValueError,"drift"):
            m.render(self.old.parent)
        with self.assertRaises(FileExistsError):
            m.deploy(self.parent,self.target,True)
        for file in ("tw_lean.py","tw_live.py","vtc22.py","q64_live.py","q64_audit.py"):
            src=self.target/file
            original=blob(src)
            src.write_bytes(original+b"\n")
            with self.assertRaisesRegex(ValueError,"drift"):
                m.deploy(self.parent,self.target,False)
            src.write_bytes(original)


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        coverage_fixture.Coverage.setUpClass()
        cls.addClassCleanup(coverage_fixture.Coverage.doClassCleanups)

    def setUp(self):
        f=coverage_fixture.Coverage()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.fx=f
        self.layout=f.layout
        self.fx.files["tw_lean.py"]=m.cross26.projection(f.files["tw_lean.py"])
        self.assertEqual({k:m.sha(self.fx.files[k]) for k in m.SITE},m.SITE)
        ctx=SimpleNamespace(**dict(vars(m.review),SITE=m.SITE))
        self.service=m.review.bind(type(f).service,review=ctx)
        self.owner=self.service(f,"verifyC",None,7168)

    def steps(self,owner):
        report=owner/"report.json"
        proj=m.projection(owner,report)
        direct=owner/"long26-vtc.json"
        emit(direct,[self.fx.case.audit.inspect(owner,proj,proj["mode"])])
        return owner,report,direct

    def test_four_rank_guard(self):
        measure=self.service(self.fx,"measureC",self.owner,7168)
        for owner in (self.owner,measure):
            result=m.coverage(*self.steps(owner),self.layout)
            self.assertEqual(result["fallback_per_rank"],dict(layout=48,unverified_shape=96))
            self.assertEqual(result["guard_bypass_steps"],[3,4])
            self.assertEqual(result["guard_bypass_calls"],2*48*4)
            self.assertEqual(result["direct_calls"],192)
            self.assertEqual(result["verified_calls"],192 if owner==self.owner else 0)
            self.assertFalse(result["formal_performance"] or result["numerical_gate_passed"]
                             or result["numerical_credit_for_fallback"])
            self.assertEqual(result["projection"]["pins"],m.SITE)
            self.assertEqual(result["guard_source_sha256"],m.COVERAGE)
            self.assertEqual(result["ba_order"],"logical")
        self.assertTrue(result["prior_shape_coverage_complete"])

    def test_parent_or_old_coverage_insufficient(self):
        with self.assertRaises(ValueError):
            m.projection(self.fx.v,self.fx.v/"report.json")
        measure=self.service(self.fx,"missing",self.owner,7296)
        args=self.steps(measure)
        result=m.coverage(*args,self.layout)
        self.assertFalse(result["prior_shape_coverage_complete"])
        self.assertEqual(result["unverified_vtc_shapes"],["4,7296,0,4"])
        self.assertEqual(result["unverified_projection_rows"],[7300])
        with patch.object(sys,"argv",["long26","coverage",*map(str,args),"--layout",str(self.layout)]), \
             patch("builtins.print"),self.assertRaises(SystemExit) as exc:
            m.main()
        self.assertEqual(exc.exception.code,2)

    def test_rank_and_guard_drift(self):
        args=self.steps(self.owner)
        changed=m.guard.ALLOWED-{(20,896,0,20)}|{(18,896,0,18)}
        with patch.object(m.review.guard,"allowed",return_value=changed), \
             self.assertRaisesRegex(ValueError,"guard geometry"):
            m.coverage(*args,self.layout)
        trace=self.owner/"candidate/q38_weave/rank-3.jsonl"
        events=rows(blob(trace))
        events[0]["core"]=m.cross26.PARENT_LEAN
        emit(trace,events)
        with self.assertRaisesRegex(ValueError,"projection worker"):
            m.coverage(*args,self.layout)
