"""Synthetic tests of the S38 audit. No device, service or timing."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import measure41 as a
import proof38 as p
import test_proof38 as fx


class Controls(unittest.TestCase):
    def setUp(self):
        old = fx.Receipts()
        old.setUp()
        self.addCleanup(old.doCleanups)
        self.owner,self.folder,self.pids = old.owner,old.folder,old.pids
        for i in range(4):
            self.write(i,mode="measure")

    def write(self,i,**kw):
        (self.folder/f"rank-{i}.json").write_text(json.dumps(dict(fx.receipt(i),**kw)))

    def test_isolated_adaptation(self):
        ranks = a.resident(self.owner,self.pids)
        self.assertEqual([x["pid"] for x in ranks],self.pids)
        self.assertEqual(sum(r["exact_roundtrips"] for r in ranks),692)
        with self.assertRaisesRegex(ValueError,"role or mode"):
            p.resident(self.owner,self.pids,role="candidate",mode="measure")
        for group in ([87,88,89],self.pids[::-1],[87,88,88,90],[87,88,89,90.]):
            with self.assertRaises(ValueError):
                a.resident(self.owner,group)
        with patch.object(a,"PROOF_CODE","0"*64), self.assertRaisesRegex(ValueError,"source drift"):
            a.resident(self.owner,self.pids)

    def test_resident_drift(self):
        for changes in (dict(mode="verify"),dict(mode="measure",source=p.o.LIVE),
                        dict(mode="measure",packer="parent"),dict(mode="measure",weights=172),
                        dict(mode="measure",source_storages_released=172),
                        dict(mode="measure",exact_roundtrips=172),
                        dict(mode="measure",physical=4),dict(mode="measure",pid=90.)):
            self.write(3,**changes)
            with self.subTest(changes=changes), self.assertRaises((ValueError,RuntimeError)):
                a.resident(self.owner,self.pids)


class Audit(unittest.TestCase):
    setUpClass = classmethod(fx.Verification.setUpClass.__func__)

    def setUp(self):
        fx.Verification.setUp(self)
        self.work = self.fx.root/"evidence"/"work"
        self.work.mkdir(parents=True)
        shutil.copytree(self.site,self.work/"site")
        native = self.fx.root/p.q64.qa.BASELINE/"native"
        native.mkdir(parents=True)
        p.emit(native,"ENTRY_PLAN",dict(arm="A",plugins="ascend,ascend_service_profiling",
                                        profiling=False,base_env_sha="same"))
        self.out = self.work/"reports"
        self.out.mkdir()
        self.measure = self.stage("new-measure",7168)
        self.payload = p.read(self.measure/"report.json")
        self.link = json.loads(self.payload)["verification"]

    def stage(self,name,n):
        owner = self.service(self.fx,name,self.owner,n)
        root = owner/"candidate"
        d = root/"q38_resident38"
        d.mkdir()
        for i in range(4):
            p.emit(d,f"rank-{i}",dict(fx.receipt(i),mode="measure"))
        path = root/"ENTRY_PLAN.json"
        plan = json.loads(p.read(path))
        plugins = "ascend,ascend_service_profiling,q38_weave"
        plan.update(plugins=plugins,base_env_sha="same",
                    plugin_env=dict(PYTHONPATH=str((root/"site").resolve()),VLLM_PLUGINS=plugins,
                                    Q38_WEAVE_MODE="measure",Q38_WEAVE_DIR=str((root/"q38_weave").resolve())))
        path.write_text(json.dumps(plan))
        return owner

    def review(self,owner,payload,status):
        original = p.coverage
        with patch.object(p,"coverage",side_effect=lambda *v:original(*v[:3],self.fx.layout)):
            return a.review(self.work,owner,dict(verification=self.link),payload,status,self.out)

    def test_full_fixture_and_prior(self):
        self.assertEqual(len(a.launch(self.measure,self.link)),64)
        result = self.review(self.measure,self.payload,2)
        self.assertEqual(result["audit_exit"],2)
        self.assertEqual(result["exact_roundtrips"],692)
        self.assertTrue(result["prior_shape_coverage_complete"])
        self.assertEqual(result["projection_observed_steps_per_rank"],1)
        self.assertEqual(result["projection_eligible_steps_from_engine"],3)
        self.assertEqual(result["projection_observed_layers_per_rank"],63)
        self.assertEqual(result["vtc_direct_calls"],192)
        self.assertEqual(result["vtc_verified_calls"],0)
        self.assertFalse(any(result[k] for k in (
            "throughput_claim","full_state_credit","formal","formal_pairs","numerical_gate_passed",
            "all_projection_steps_observed","profiling","observer","measured_boundary_checks")))

    def test_extra_shape_vetoes_even_perfect_http(self):
        owner = self.stage("uncovered",7296)
        report = json.loads(p.read(owner/"report.json"))
        report.update(measured_exact=32,exact_streams=34,first_differences=[])
        result = self.review(owner,json.dumps(report).encode(),0)
        self.assertFalse(result["prior_shape_coverage_complete"])
        self.assertEqual(result["uncovered_projection_rows"],[7300])
        self.assertEqual(result["uncovered_vtc_shape_layers"],48)
        self.assertEqual(result["audit_exit"],2)
        self.assertFalse(result["formal"])

    def test_mismatch_and_missing_records(self):
        path = self.measure/"candidate/q38_resident38/rank-2.json"
        row = json.loads(p.read(path))
        row["pid"]+=10
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError,"worker identity"):
            self.review(self.measure,self.payload,2)
        path.unlink()
        with self.assertRaisesRegex(ValueError,"inventory"):
            a.resident(self.measure,[87,88,89,90])

    def test_observer_or_profile_veto(self):
        raw = self.measure/"candidate/ENTRY_PLAN.json"
        plan = json.loads(p.read(raw))
        for change in (dict(profiling=True),dict(simultaneous=False),dict(base_env_sha="other"),
                       dict(plugins=plan["plugins"]+",q38_observe"),
                       dict(plugin_env=dict(plan["plugin_env"],Q38_WEAVE_MODE="verify")),
                       dict(verification=dict(self.link,owner="other"))):
            raw.write_text(json.dumps(dict(plan,**change)))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,"observer"):
                a.launch(self.measure,self.link)
        raw.write_text(json.dumps(plan))
        (self.measure/"Bobs").mkdir()
        with self.assertRaisesRegex(ValueError,"observer"):
            a.launch(self.measure,self.link)

    def test_reaudit_only_and_immutable_report(self):
        lists=self.work/"site"
        data=b"synthetic"
        (lists/(a.VERIFY+".evidence")).write_bytes(data)
        listing=lists/(self.measure.name+".evidence")
        listing.write_bytes(data)
        http=json.loads(self.payload)
        http["manifest_sha256"]=p.digest(data)
        payload=json.dumps(http).encode()
        rec=subprocess.CompletedProcess([],2,stdout=payload)
        args=(self.work,self.measure,self.link,lists)
        with patch.object(a,"EVIDENCE",p.digest(data)),patch.object(subprocess,"run",return_value=rec) as run:
            self.assertEqual(a.replay(*args),(payload,2))
            cmd=run.call_args.args[0]
            self.assertIn("audit",cmd)
            self.assertNotIn("run",cmd)
            self.assertNotIn("plan",cmd)
            with self.assertRaisesRegex(ValueError,"supplied report"):
                a.replay(*args,self.measure/"report.json")
            rec.returncode=0
            with self.assertRaisesRegex(ValueError,"measured receipt"):
                a.replay(*args)
            rec.returncode=2
            listing.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError,"measured receipt"):
                a.replay(*args)

    def test_cli_rejects_missing_prior_and_existing_out(self):
        with patch.object(sys,"argv",["measure41.py","prior",str(self.work)]), \
             self.assertRaises(ValueError):
            a.main()
        for out in (self.out,self.work/"site"/"unsafe",self.measure/"new"):
            with patch.object(sys,"argv",["measure41.py","audit",str(self.work),
                                          str(self.measure),"--reports",str(out)]), \
                 self.assertRaises((ValueError,FileExistsError)):
                a.main()


if __name__=="__main__":
    unittest.main()
