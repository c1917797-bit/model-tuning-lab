"""Synthetic sealed-owner fixtures only. No NPU or private logs."""
from types import ModuleType
import unittest
from unittest.mock import patch

import test_stack_layout22 as case
import test_vtc22b as worker
import vtc22_guard as g
from test_vtc22_audit import emit


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case.WholeGroup.setUpClass()
        cls.addClassCleanup(case.WholeGroup.doClassCleanups)

    def setUp(self):
        self.fx = case.WholeGroup()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.sv = self.fx.v
        self.sm = self.fx.case.fixture("tw22-sm64.mock",self.sv)
        self.fx.case.edit_worker(self.sv, lambda r:case.bypass(r[4]))
        self.layout = self.fx.root/"sv-layout.json"
        self.coverage = self.fx.root/"sm-coverage.json"
        self.out = self.fx.root/"new"
        self.args = (self.sv,self.layout)
        pins = patch.dict(g.OWNERS)
        pins.start()
        self.addCleanup(pins.stop)
        self.seal("verify")
        self.seal("measure")

    def seal(self, mode, doc=None):
        root,path = self.args if mode=="verify" else (self.sm,self.coverage)
        if doc is None:
            doc = g.audit.inspect(*self.fx.summary(root))
        emit(path,[doc])
        g.OWNERS[mode] = root.name,g.sha(path.read_bytes())

    def test_build_reopen_and_counterfactual(self):
        expected = [(2,7170,0,2),(4,8000,0,4)]
        doc = g.generate(*self.args,self.out,True)
        self.assertEqual(doc["allowed_shapes"],expected)
        self.assertFalse(doc["deployed"])
        self.assertEqual(g.generate(*self.args,self.out,False),doc)
        self.assertEqual(g.sha((self.out/"vtc22.py").read_bytes()),doc["module_sha256"])
        with self.assertRaises(FileExistsError):
            g.generate(*self.args,self.out,True)
        counts = g.counterfactual(*self.args,self.sm,self.coverage)
        self.assertTrue(counts["counterfactual_only"])
        self.assertFalse(counts["executed"])
        self.assertEqual(counts["expected_native_calls"],4*48)
        self.assertEqual(counts["expected_direct_calls"],3*4*48)
        self.assertNotIn((4,1150,0,4),doc["allowed_shapes"])

    def test_worker_still_reads_once_and_respects_orientation(self):
        guarded = ModuleType("guarded")
        exec(g.render({(2,4,0,2)}),vars(guarded))
        with patch.object(worker,"v",guarded):
            for verify in (True,False):
                for mode in ("normal","reverse"):
                    rec,reads = worker.Groups().run_case(mode,verify)
                    self.assertEqual(reads,[12])
                    if mode=="normal":
                        self.assertEqual(rec["hits"],g.LAYERS)
                        self.assertEqual(rec["checked"],48 if verify else 0)
                    else:
                        self.assertEqual(rec["shape"],[2,4,4,0])
                        self.assertEqual(rec["fallback"],{"unverified_shape":48})
                        self.assertEqual((rec["hits"],rec["checked"]),([],0))

    def test_partial_union_not_authorized(self):
        def partial(records):
            for r in records[2:4]:
                r["hits"].pop(r["step"])
                r.update(checked=47,fallback={"alias":1})
        self.fx.case.edit_worker(self.sv,partial)
        self.seal("verify")
        self.assertEqual(g.allowed(*self.args),{(2,7170,0,2)})

    def test_untrusted_or_changed_source(self):
        with self.assertRaises(ValueError):
            g.allowed(self.sm,self.layout)
        with patch.object(g,"PARENT","0"*64),self.assertRaises(ValueError):
            g.render({(2,4,0,2)})
        self.layout.write_bytes(self.layout.read_bytes()+b" ")
        with self.assertRaises(ValueError):
            g.allowed(*self.args)

    def test_failed_or_different_rank_after_repin(self):
        path = self.sv/"candidate/q38_weave/vtc22/vtc22-0.jsonl"
        events = case.rows(path.read_bytes())
        for change in (dict(failed=[0]),dict(checked=47),dict(shape=[4,8000,8000,0]),
                       dict(calls=events[2]["calls"][:-1])):
            altered = list(events)
            altered[2] = dict(events[2],**change)
            emit(path,altered)
            with self.assertRaisesRegex(ValueError,"rank digest"):
                g.allowed(*self.args)
            d = case.read(self.layout)
            d["sha256"][path.name] = g.sha(path.read_bytes())
            self.seal("verify",d)
            with self.assertRaises(ValueError):
                g.allowed(*self.args)

    def test_no_credit_for_bypass_or_timing(self):
        d = case.read(self.layout)
        for key,value in (("verified_calls",4*48*4),("mode","measure"),
                          ("numerical_credit_for_fallback",True),("source_sha256","0"*64)):
            self.seal("verify",dict(d,**{key:value}))
            with self.assertRaises(ValueError):
                g.allowed(*self.args)


if __name__=="__main__":
    unittest.main()
