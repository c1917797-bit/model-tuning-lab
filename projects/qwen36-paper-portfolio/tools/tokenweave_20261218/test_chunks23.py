"""Offline chunk-history regression using the synthetic three-owner TP4 fixture."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import sys
import unittest
from unittest.mock import patch

import chunks23 as c
import test_triangle23 as fixture


class Chunks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=fixture.ArmAudit
        f.setUpClass()
        cls.addClassCleanup(f.doClassCleanups)
        cls.case=f.case
        cls.ctl=f.ctl

    def test_upstream_vs_reduce(self):
        arms=(self.ctl,self.case.b,self.case.a)
        report=c.summarize(arms,fixture.CLASSES,False)
        for name,count in (("AB",32),("BR",32),("AR",0)):
            pair=report["pairs"][name]
            self.assertEqual(pair["totals"]["anchors"],384)
            self.assertEqual(pair["totals"]["first_observed"]["all_reduce"],count)
            self.assertEqual(pair["totals"]["input_diff"],0)
            self.assertIsNone(pair["all_input_differences_have_distinct"]["through_chunks"])
            self.assertEqual(pair["by_position"][0]["anchors"],32)
            self.assertEqual(pair["nonzero"]["anchors"],352)
            self.assertEqual(pair["by_free_output"]["first"]["anchors"],12)
            self.assertEqual(pair["by_free_output"]["exact"]["anchors"],31*12)
        self.assertFalse(report["causal_attribution"] or report["numerical_gate_passed"])

    def test_288_differences_do_not_prove_changed_chunks(self):
        # 24 requests differ at all 12 anchors in A. Only 23 have changed
        # logical boundaries, one differs in physical placement alone.
        a=deepcopy(self.ctl)
        for k in c.KEYS[2:26]:
            physical=k=="request-23"
            lengths=[7168]*9+[1024] if physical else [7000,7336]+[7168]*7+[1024]
            h=[]
            for q in lengths:
                slot=int(physical)
                h.append((sum(row[1] for row in h),q,slot,slot,q+slot,1+slot))
            a[1]["records"][k]["history"]=h
            for pos in c.ANCHORS:
                row=a[2][k,pos]
                start,q,slot,offset,total,_=next(r for r in h if r[0]+r[1]>pos)
                row["loc"].update(row=pos-start+offset,start=start,slot=slot,q=q,total=total,
                                  length=total,local=pos-start+offset)
                row["inputs"][3]="changed"
        pairs=c.summarize((a,self.case.b,self.case.a),None,False)["pairs"]
        for pair in (pairs["AB"],pairs["AR"]):
            self.assertEqual(pair["totals"]["input_diff"],288)
            self.assertEqual(pair["totals"]["input_diff_same_through_chunks"],12)
            self.assertEqual(pair["totals"]["input_diff_same_through_history"],0)
            self.assertEqual(pair["by_match"]["last_chunk"]["same"]["input_diff"],288)
            self.assertEqual(pair["by_position"][0]["input_diff"],24)
            self.assertEqual(pair["by_last_chunk_membership"]["both"]["input_diff"],48)
            self.assertEqual(pair["first_input_by_position"],{0:24})
            self.assertEqual(pair["requests_without_input_diff"],8)
            self.assertEqual(pair["by_joint_prefix"]["same_chunks_different_physical"]["input_diff"],12)
            self.assertFalse(pair["all_input_differences_have_distinct"]["through_chunks"])
            self.assertTrue(pair["all_input_differences_have_distinct"]["through_history"])
            first=pair["requests"]["request-23"]["first_input_difference"]
            self.assertEqual(first["input_diff_ranks"],[3])
            self.assertFalse(first["same"]["through_frame_width"])
        self.assertEqual(pairs["BR"]["totals"]["input_diff"],0)

    def test_no_future_or_bad_history(self):
        key="request-10"
        arm=self.ctl
        left=c.chunks(arm[1]["records"][key]["history"])
        right=c.chunks(left[:-2]+((57344,7000,0,0,7000,1),(64344,1192,0,0,1192,1)))
        sample=arm[2][key,0]
        flags=c.relation(left,right,sample,sample,0)["same"]
        self.assertTrue(flags["through_chunks"] and flags["through_history"])
        self.assertFalse(flags["all_chunks"] or flags["last_chunk"])
        with self.assertRaisesRegex(ValueError,"ABI"):
            c.chunks((left[0][:-1],)+left[1:])
        with self.assertRaisesRegex(ValueError,"geometry"):
            c.chunks(left[1:])
        with self.assertRaisesRegex(ValueError,"incomplete prefill"):
            c.chunks(left[:-1])
        with self.assertRaisesRegex(ValueError,"history vs projection"):
            c.locate(left,0,dict(sample["loc"],row=2))

    def test_same_cli_and_report_binding(self):
        t=c.triangle
        case=self.case
        root=case.root
        a=root/"free-native"
        a.mkdir()
        common=["--helpers",root,"--frozen",root/"window.json"]
        pb,ra=root/"pb.json",root/"ra.json"
        def run(main,argv,exit_two=False):
            capture=io.StringIO()
            with patch.object(sys,"argv",list(map(str,argv))),redirect_stdout(capture):
                if exit_two:
                    with self.assertRaises(SystemExit) as exc:
                        main()
                    self.assertEqual(exc.exception.code,2)
                else:
                    main()
            return capture.getvalue().encode()
        original=t.p.inspect
        def observed(ctx,owner,role):
            return self.ctl if owner==a and role=="Aobs" else original(ctx,owner,role)
        with patch.object(t.p,"setup",return_value=case.ctx),patch.object(t.p,"inspect",observed), \
                patch.object(t.trees,"load_trees",return_value=fixture.CLASSES):
            pb.write_bytes(run(t.p.main,["probe23.py","audit","Bobs",*common,
                "--owner",case.source,"--control",a],True))
            ra.write_bytes(run(t.replay.main,["replay23.py","audit",*common,
                "--owner",case.owner,"--source",case.source],True))
            cmd=["chunks23.py",*common,"--control",a,"--candidate",case.source,"--replay",case.owner,
                 "--report",pb,"--replay-report",ra]
            raw=run(c.main,cmd)
            result=json.loads(raw)
            self.assertEqual(result["source_file"],c.digest(c.__file__))
            self.assertEqual(result["triangle_sha256"],c.digest(t.__file__))
            self.assertEqual(result["free_audit"],c.digest(pb))
            self.assertEqual(result["replay_audit"],c.digest(ra))
            self.assertEqual(result["pairs"]["AB"]["totals"]["anchors"],384)
            self.assertNotIn(self.ctl[1]["records"]["request-04"]["prompt"].encode(),raw)
            self.assertNotIn(self.ctl[2]["request-04",0]["inputs"][0].encode(),raw)
            for path in (pb,ra):
                old=path.read_bytes()
                path.write_bytes(old+b" ")
                with self.assertRaisesRegex(ValueError,"receipt drift"):
                    run(c.main,cmd)
                path.write_bytes(old)


if __name__=="__main__":
    unittest.main()
