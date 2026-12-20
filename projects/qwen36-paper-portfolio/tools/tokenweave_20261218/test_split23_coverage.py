"""Synthetic Q32 split coverage. Never imports Ascend or opens a device."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import split23_coverage as cov
import split23_deploy as gen
import stack22
import test_vtc22_audit as fixture
from test_vtc22_audit import emit, load
from vtc22_coverage import LAYERS, blob, rows, sha


class Split(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx=fixture.Receipt
        fx.setUpClass()
        cls.addClassCleanup(fx.doClassCleanups)
        cls.parent=fx.root/"stack22"
        cls.output=fx.root/"split23"
        cls.old=stack22.deploy(fx.tri,cls.parent,True)
        cls.doc=gen.deploy(cls.parent,cls.output,True)
        with patch.dict(sys.modules,vtc22=load(cls.output/"vtc22.py")):
            cls.audit=load(cls.output/"vtc22_audit.py")

    def setUp(self):
        self.fx=fixture.Receipt("test_matching_reports")
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fx.stage=Path(tmp.name)
        self.fx.new=self.output
        self.fx.doc=self.doc

    def service(self,mode="verify",special=None):
        with patch.object(fixture,"audit",self.audit):
            root,report=self.fx.fixture(mode,special)
        verify=mode=="verify"
        if verify:
            for rank in range(4):
                path=root/"candidate"/"q38_weave"/f"rank-{rank}.jsonl"
                data=rows(blob(path))
                for r in data[1:]:
                    r.update(input_checks=189,input_failed=[])
                emit(path,data)
        def add(log):
            for r in log[2:]:
                r["split23"]=dict(layers=LAYERS,parts=288,view_counts=[2]*48,views=96,copies=192,
                                  checked=288 if verify else 0,failed=[],fallback={})
        self.fx.modify(root,add)
        return root,report

    def summary(self,root,report):
        projection=root/"projection.json"
        direct=root/"direct.json"
        emit(projection,[report])
        emit(direct,[self.audit.inspect(root,report,report["mode"])])
        return root,projection,direct

    def test_build_reopen_and_owner(self):
        self.assertEqual(self.old["manifest_sha256"],gen.PARENT)
        self.assertEqual(gen.deploy(self.parent,self.output,False),self.doc)
        changed={name for name,h in self.old["files"].items() if self.doc["files"][name]!=h}
        self.assertEqual(changed,{"tw_live.py","vtc22.py","vtc22_audit.py"})
        self.assertEqual({name:sha(blob(self.output/name)) for name in cov.SITE},cov.SITE)
        self.assertEqual(self.audit.PIN,gen.WORKER)
        with self.assertRaises(FileExistsError):
            gen.deploy(self.parent,self.output,True)
        with self.assertRaisesRegex(ValueError,"independent"):
            gen.deploy(self.parent,self.parent/"do-not-create",True)
        v,_=self.service()
        proof=gen.alt.proof(v,self.output,self.doc)
        self.assertEqual(proof["actual_input_checks"],4*70*189)
        m,_=self.service("measure")
        with self.assertRaisesRegex(ValueError,"verification owner"):
            gen.alt.proof(m,self.output,self.doc)

    def test_reject_modified_output(self):
        path=self.fx.stage/"other"
        gen.deploy(self.parent,path,True)
        (path/"vtc22.py").write_bytes(b"pass\n")
        with self.assertRaisesRegex(ValueError,"drift"):
            gen.deploy(self.parent,path,False)

    def test_complete_verify_and_measure(self):
        v=self.summary(*self.service())
        m=self.summary(*self.service("measure"))
        for args in (v,m+v):
            doc=cov.inspect(*args)
            verify=args==v
            self.assertTrue(doc["coverage_complete"])
            self.assertEqual(doc["split23"],dict(layers=13440,parts=80640,views=26880,copies=53760,
                             checked=80640 if verify else 0,zero_view_layers=0))
            self.assertEqual(doc["actual_input_checks"],52920 if verify else 0)
            self.assertFalse(doc["formal"])
            self.assertEqual(doc["verified_calls"],13440 if verify else 0)
            self.assertFalse(doc["numerical_credit_for_fallback"])
        self.assertTrue(doc["prior_shape_coverage_complete"])
        with self.assertRaisesRegex(ValueError,"verification required"):
            cov.inspect(*m)

    def test_new_geometry_retains_report_and_exits_two(self):
        v=self.summary(*self.service())
        m=self.summary(*self.service("measure",[(1,7296,1,2)]))
        result=subprocess.run([sys.executable,"-B",cov.__file__,*m,
                               "--verified",v[0],"--verify-report",v[1],"--verify-vtc",v[2]],
                              capture_output=True)
        self.assertEqual(result.returncode,2,result.stderr)
        answer=json.loads(result.stdout)
        self.assertEqual(answer["unverified_split_shape_layer_view_count"],48)
        self.assertEqual(answer["unverified_merge_shape_layer_count"],48)
        self.assertEqual(answer["unverified_projection_rows"],[7298])
        self.assertFalse(answer["coverage_complete"])

    def test_split_bypass_independent_of_merge(self):
        stage,report=self.service()
        def drop(x):
            x[2]["split23"].update(layers=LAYERS[:-1],parts=282,views=94,copies=188,
                                   checked=282,view_counts=[2]*47,fallback={"split_abi":1})
        self.fx.modify(stage,drop)
        prior=self.summary(stage,report)
        doc=cov.inspect(*prior)
        self.assertEqual(doc["split_fallback_per_rank"],{"split_abi":1})
        self.assertEqual(doc["split23"]["parts"],80616)
        self.assertFalse(doc["coverage_complete"])
        self.assertTrue(doc["all_observed_edges_direct"])
        m=self.summary(*self.service("measure"))
        with self.assertRaisesRegex(ValueError,"incomplete prior"):
            cov.inspect(*m,*prior)

    def test_all_copies_no_views(self):
        stage,report=self.service()
        self.fx.modify(stage,lambda rows:rows[2]["split23"].update(
                         views=0,view_counts=[0]*48,copies=288))
        doc=cov.inspect(*self.summary(stage,report))
        self.assertEqual(doc["incomplete_split_steps"],[1])
        self.assertFalse(doc["coverage_complete"])

    def test_rank_drift_or_numeric_mismatch(self):
        stage,report=self.service()
        args=self.summary(stage,report)
        self.fx.modify(stage,lambda rows:rows[2]["split23"].update(
                       views=95,view_counts=[1]+[2]*47,copies=193),[1])
        with self.assertRaisesRegex(ValueError,"rank disagreement"):
            cov.inspect(*args)
        self.fx.modify(stage,lambda rows:rows[2]["split23"].update(failed=[15]))
        with self.assertRaisesRegex(ValueError,"numerical"):
            cov.inspect(*args)

    def test_hidden_input_failure_in_prior(self):
        v=self.summary(*self.service())
        m=self.summary(*self.service("measure"))
        f=v[0]/"candidate/q38_weave/rank-3.jsonl"
        events=rows(blob(f))
        events[-1]["input_failed"]=[188]
        emit(f,events)
        with self.assertRaisesRegex(ValueError,"ALT input"):
            cov.inspect(*m,*v)

    def test_invalid_component_counts(self):
        root,_=self.service()
        path=root/"candidate/q38_weave/vtc22/vtc22-0.jsonl"
        log=rows(blob(path))[:3]
        valid=log[2]["split23"]
        for change in (dict(checked=0),dict(view_counts=[2]*46+[1,3]),dict(views=95),
                       dict(copies=191),dict(parts=287),dict(layers=[0]*48),
                       dict(fallback={"unknown":1}),dict(failed=[9])):
            log[2]["split23"]=dict(valid,**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                cov.check_worker(b"\n".join(json.dumps(r).encode() for r in log),0,"verify",87)


if __name__=="__main__":
    unittest.main()
