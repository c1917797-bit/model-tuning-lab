"""Synthetic Q64 engine timelines, sealed historical shapes and live rank logs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import guard23_coverage as review
import guard23_deploy as deploy
import test_stack_layout22 as case
from test_vtc22_audit import emit, load
from vtc22_coverage import blob, read, rows, sha


def deny(r):
    r.update(hits=[],checked=0,fallback={"unverified_shape":48})


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case.WholeGroup.setUpClass()
        cls.addClassCleanup(case.WholeGroup.doClassCleanups)

    def setUp(self):
        fx=case.WholeGroup()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.root=fx.root
        self.case=fx.case
        # The prior fixture supplies a synthetic VTC record for every approved
        # shape. Only the digest of this test source is overridden.
        self.prior=fx.v
        doc=case.supplement.inspect(*fx.summary(self.prior))
        for rank in range(4):
            path=self.prior/"candidate"/"q38_weave"/"vtc22"/f"vtc22-{rank}.jsonl"
            head,bound,example,*_=rows(blob(path))
            events=[head,bound]
            for i,shape in enumerate(sorted(deploy.ALLOWED),1):
                s,p,_,_=shape
                events.append(dict(example,shape=shape,spec=s//2,requests=s//2+1,
                                   scheduled=s+p,step=i))
            emit(path,events)
            doc["sha256"][path.name]=sha(blob(path))
        doc.update(steps=25,completed_steps=25,readbacks_per_rank=25,
                   direct_calls=25*48*4,verified_calls=25*48*4,
                   shape_layer_counts_per_rank={",".join(map(str,v)):48 for v in deploy.ALLOWED})
        self.layout=self.root/"synthetic-layout.json"
        emit(self.layout,[doc])
        historical=review.guard.allowed
        def replay_fixture(owner,layout):
            self.assertEqual(owner,self.root/review.guard.OWNERS["verify"][0])
            with patch.dict(review.guard.OWNERS,verify=(self.prior.name,sha(blob(self.layout)))):
                return historical(self.prior,layout)
        binding=patch.object(review.guard,"allowed",side_effect=replay_fixture)
        binding.start()
        self.addCleanup(binding.stop)
        self.files=dict(self.case.files)
        self.files["vtc22.py"]=review.guard.render(deploy.ALLOWED)
        for f in ("vtc22_audit.py","tw_live.py"):
            self.files[f]=self.files[f].replace(deploy.OLD.encode(),deploy.GUARD.encode())
        self.case.files=self.files
        self.assertEqual({n:sha(self.files[n]) for n in deploy.SITE},review.SITE)
        self.assertEqual(sha(self.files["vtc22_audit.py"]),deploy.AUDIT)
        for name in ("vtc22.py","vtc22_audit.py"):
            (self.root/name).write_bytes(self.files[name])
        with patch.dict(sys.modules,vtc22=load(self.root/"vtc22.py")):
            self.case.audit=load(self.root/"vtc22_audit.py")
        self.v=self.service("v")

    def service(self,name,previous=None,p=7168):
        cov=SimpleNamespace(**dict(vars(review.q64),SITE=review.SITE))
        fixture=review.bind(type(self.case).fixture,cov=cov)
        root=fixture(self.case,name,previous,p)
        def edit(log):
            case.bypass(log[3])
            for r in log[2:]:
                if r["shape"] and tuple(r["shape"]) not in deploy.ALLOWED:
                    deny(r)
        self.case.edit_worker(root,edit)
        return root

    def summary(self,root):
        report=root/"report.json"
        proj=review.projection(root,report)
        direct=root/"summary.json"
        emit(direct,[self.case.audit.inspect(root,proj,proj["mode"])])
        return root,report,direct

    def check(self,root):
        return review.inspect(*self.summary(root),self.layout)

    def test_verify_and_measure(self):
        for root in (self.v,self.service("m",self.v)):
            answer=self.check(root)
            self.assertEqual(len(answer["guard_allowed_shapes"]),25)
            self.assertEqual(answer["guard_bypass_steps"],[3,4])
            self.assertEqual(answer["guard_bypass_calls"],2*48*4)
            self.assertEqual(answer["guard_bypass_shape_steps"],{"4,1982,0,4":1,"2,7170,0,2":1})
            self.assertEqual(answer["fallback_per_rank"],{"layout":48,"unverified_shape":96})
            self.assertEqual(answer["direct_calls"],192)
            self.assertEqual(answer["verified_calls"],192 if root==self.v else 0)
            self.assertFalse(answer["numerical_credit_for_fallback"])
            self.assertFalse(answer["formal"])
            self.assertTrue(answer["guard_bypass_observed"])
        self.assertTrue(answer["prior_shape_coverage_complete"])

    def test_first_measurement_on_admitted_but_not_currently_verified_shape(self):
        # 7296 was in the old guard. It was never exercised by this verify.
        m=self.service("m",self.v,7296)
        answer=self.check(m)
        self.assertFalse(answer["prior_shape_coverage_complete"])
        self.assertEqual(answer["unverified_vtc_shapes"],["4,7296,0,4"])
        self.assertEqual(answer["unverified_vtc_shape_layer_count"],48)
        self.assertEqual(answer["unverified_projection_rows"],[7300])
        with patch.object(sys,"argv",["coverage",*map(str,self.summary(m)),"--layout",str(self.layout)]), \
             patch("builtins.print") as print_record, self.assertRaises(SystemExit) as exc:
            review.main()
        self.assertEqual(exc.exception.code,2)
        self.assertEqual(json.loads(print_record.call_args.args[0]),review.q64.canonical(answer))

    def test_prior_is_reopened(self):
        self.assertEqual(review.policy(self.v,self.layout),deploy.ALLOWED)
        prior=self.prior/"candidate/q38_weave/vtc22/vtc22-3.jsonl"
        prior.write_bytes(blob(prior)+b"\n")
        with self.assertRaisesRegex(ValueError,"rank digest"):
            self.check(self.v)

    def test_same_size_wrong_allowlist(self):
        changed=deploy.ALLOWED-{(20,896,0,20)}|{(18,896,0,18)}
        with patch.object(review.guard,"allowed",return_value=changed), \
             self.assertRaisesRegex(ValueError,"guard geometry"):
            self.check(self.v)

    def test_exact_914_step_and_corrupt_receipts(self):
        events=rows(blob(self.v/"candidate/q38_weave/vtc22/vtc22-0.jsonl"))
        step=dict(events[4],spec=9,scheduled=914,requests=10,shape=[18,896,0,18])
        def audit(**patches):
            events[4]=dict(step,**patches)
            return review.check_worker(case.encoded(events),0,"verify",87,deploy.ALLOWED)
        self.assertEqual(audit()[2]["fallback"],{"unverified_shape":48})
        for change in (
                dict(shape=[20,896,0,20],spec=10,scheduled=916,requests=11),
                dict(fallback={"alias":48}),
                dict(hits=step["calls"],checked=48,fallback={}),
                dict(hits=step["calls"][:1],checked=1,fallback={"unverified_shape":47}),
                dict(fallback={"unverified_shape":47,"alias":1}),
                dict(checked=1),dict(readbacks=0),dict(shape=None),dict(failed=[1]),
                dict(shape=[18,896,0,0]),dict(scheduled=916),dict(spec=8)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                audit(**change)

    def test_rank_drift_and_upstream_gate(self):
        root,report,vtc=self.summary(self.v)
        self.case.edit_worker(self.v,lambda r:r[4].update(shape=[4,1982,1982,0]),ranks=[3])
        with self.assertRaisesRegex(ValueError,"rank disagreement"):
            review.inspect(root,report,vtc,self.layout)
        new=self.service("second")
        self.case.edit_worker(new,lambda r:case.bypass(r[2]))
        with self.assertRaisesRegex(ValueError,"zero direct writes"):
            self.check(new)


if __name__=="__main__":
    unittest.main()
