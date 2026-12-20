"""Local verification of the narrow Q64 layout supplement and ordered replay."""
from contextlib import contextmanager
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import stack64_coverage22 as original
import stack_layout22 as supplement
import stack_order64b22 as replay
import test_stack64_coverage22 as synthetic
from test_vtc22_audit import emit
from vtc22_coverage import rows, read, sha


def bypass(row):
    row.update(shape=None, hits=[], checked=0, failed=[], readbacks=1, fallback={"layout":48})


def encoded(items):
    return "".join(json.dumps(r)+"\n" for r in items).encode()


@contextmanager
def local_entry(length, callback):
    """Run entry() with the actual prior/worker logic. Never launch a service."""
    mod = replay.ordered
    patches = {name:getattr(mod,name) for name in ("expected","_run","receipts","bind_prior")}
    with patch.multiple(mod,**patches,main=callback), \
         patch.object(sys,"argv",["stack_order64b22.py","plan",str(length)]):
        yield replay.entry


class WholeGroup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        synthetic.Stack64.setUpClass()
        cls.addClassCleanup(synthetic.Stack64.doClassCleanups)

    def setUp(self):
        self.case = synthetic.Stack64()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.root = self.case.root
        self.v = self.case.fixture("tw22-sv64.mock")
        self.ctx = SimpleNamespace(scope=self.root,length=65536)

    def worker(self, root):
        return rows((root/"candidate/q38_weave/vtc22/vtc22-0.jsonl").read_bytes())

    def summary(self, root):
        report = root/"report.json"
        direct = root/"summary.json"
        proj = original.projection(root,report)
        emit(direct,[self.case.audit.inspect(root,proj,proj["mode"])])
        return root,report,direct

    def test_only_complete_bypass_no_credit_original_retained(self):
        measure = self.case.fixture("measure",self.v)
        for root,mode in ((self.v,"verify"),(measure,"measure")):
            self.case.edit_worker(root,lambda x:bypass(x[4]))
            args = self.summary(root)
            with self.assertRaisesRegex(ValueError,"no index proof"):
                original.inspect(*args)
            answer = supplement.inspect(*args)
            self.assertEqual(answer["fallback_per_rank"],{"layout":48})
            self.assertEqual((answer["steps"],answer["completed_steps"]),(4,3))
            self.assertEqual(answer["coverage_pct"],75.0)
            self.assertEqual(answer["direct_calls"],3*4*48)
            self.assertEqual(answer["verified_calls"],3*4*48 if mode=="verify" else 0)
            self.assertTrue(answer["supplemental_layout_accounting"])
            self.assertFalse(answer["numerical_credit_for_fallback"])
            self.assertFalse(answer["all_observed_edges_direct"])
            self.assertFalse(answer["formal"])
            with self.assertRaisesRegex(ValueError,"no index proof"):
                original.inspect(*args)
        self.assertTrue(answer["prior_shape_coverage_complete"])

    def test_malformed_layout_or_partial_hit(self):
        for root,mode in ((self.v,"verify"),(self.case.fixture("measure",self.v),"measure")):
            worker = self.worker(root)
            row = worker[4]
            shape,hits = row["shape"],row["hits"]
            bypass(row)
            valid = row.copy()
            self.assertEqual(supplement.check_worker(encoded(worker),0,mode,87)[2]["hits"],[])
            for change in (dict(readbacks=0),dict(readbacks=2),dict(checked=1),dict(failed=[1]),
                           dict(hits=hits[:1]),dict(fallback={"layout":47}),
                           dict(fallback={"layout":47,"index":1}),dict(calls=hits[:-1]),
                           dict(shape=shape),
                           dict(shape=shape,hits=hits[:-1],fallback={"layout":1},
                                checked=47 if mode=="verify" else 0),
                           dict(shape=shape,fallback={"layout":47,"index":1})):
                with self.subTest(mode=mode,fields=list(change)):
                    worker[4] = dict(valid,**change)
                    with self.assertRaises(ValueError):
                        supplement.check_worker(encoded(worker),0,mode,87)

    def test_all_bypassed_still_fails(self):
        self.case.edit_worker(self.v,lambda x:[bypass(r) for r in x[2:]])
        with self.assertRaisesRegex(ValueError,"zero direct writes"):
            supplement.inspect(*self.summary(self.v))

    def test_bypass_cannot_verify_later_direct_shape(self):
        self.case.edit_worker(self.v,lambda x:bypass(x[4]))
        m = self.case.fixture("measure",self.v)
        result = supplement.inspect(*self.summary(m))
        self.assertFalse(result["prior_shape_coverage_complete"])
        self.assertEqual(result["unverified_vtc_shapes"],["4,1150,0,4"])
        self.assertEqual(result["unverified_vtc_shape_layer_count"],48)

    def test_divergence_and_truncation(self):
        self.case.edit_worker(self.v,lambda x:bypass(x[4]),ranks=[0,1,2])
        with self.assertRaisesRegex(ValueError,"cross-rank drift"):
            self.summary(self.v)
        self.case.edit_worker(self.v,lambda x:x.pop(4))
        with self.assertRaises(ValueError):
            supplement.inspect(*self.summary(self.v))

    def prior(self):
        self.case.edit_worker(self.v,lambda x:bypass(x[4]))
        entry,report,summary = self.summary(self.v)
        coverage = supplement.inspect(entry,report,summary)
        d = self.root/"tw22stack64"
        d.mkdir()
        (d/"tw22-sv64.json").write_bytes(report.read_bytes())
        (d/"tw22-sv64-coverage.json").write_bytes(b"")
        emit(d/"tw22-sv64-layout.json",[coverage])
        emit(d/"tw22-sv64-extra.json",[dict(owner=entry.name,manifest_sha256=replay.ordered.STACK,
            trace_sha256=list(coverage["projection_worker_sha256"].values()),verified_steps=3,
            boundary_checks=3*4*189,actual_input_checks=3*4*189)])
        return d

    def test_prior_only_binds_verified_pairs_and_retains_original(self):
        folder = self.prior()
        original_file = folder/"tw22-sv64-coverage.json"
        replacement = folder/"tw22-sv64-layout.json"
        mod = replay.ordered
        self.assertEqual(replay.coverage_file(original_file),replacement.read_bytes())
        def check_prior():
            self.assertEqual(mod.expected.__globals__["__file__"],replay.__file__)
            mod.bind_prior(self.ctx,self.root)
        with local_entry(65536,check_prior) as entry:
            entry()
        self.assertEqual(original_file.read_bytes(),b"")
        self.assertEqual(self.ctx.prior["files"][original_file.name],sha(replacement.read_bytes()))
        self.assertEqual(self.ctx.prior["verified_direct"],3*4*48)
        self.assertEqual(self.ctx.prior["verified_shape_layers"],2*48)
        self.assertEqual({key for key,_ in self.ctx.covered},{"4,8000,0,4","2,7170,0,2"})
        self.assertTrue(self.ctx.prior["verification_only"])
        with self.assertRaises(json.JSONDecodeError):
            mod.bind_prior(self.ctx,self.root)

    def test_order_refuses_q32_and_changed_supplement(self):
        folder = self.prior()
        old = folder/"tw22-sv64-coverage.json"
        new = folder/"tw22-sv64-layout.json"
        valid = read(new)
        with local_entry(32768,lambda:self.fail("Q32 should not launch")) as entry:
            with self.assertRaisesRegex(ValueError,"Q64 only"):
                entry()
        for change in (dict(supplemental_layout_accounting=False),dict(source_sha256="0"*64),
                       dict(numerical_credit_for_fallback=True)):
            emit(new,[dict(valid,**change)])
            with self.assertRaisesRegex(ValueError,"supplement drift"):
                replay.coverage_file(old)
        emit(new,[dict(valid,verified_calls=4*4*48)])
        with local_entry(65536,lambda:replay.ordered.bind_prior(self.ctx,self.root)) as entry:
            with self.assertRaisesRegex(ValueError,"verification coverage drift"):
                entry()
        emit(new,[valid])
        old.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"original empty"):
            replay.coverage_file(old)


if __name__=="__main__":
    unittest.main()
