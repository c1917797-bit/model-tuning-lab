"""Synthetic Q64 triangle and recheck. No real network, device, model or prompts."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import sys
import unittest
from unittest.mock import patch

import test_replay23 as fixture
import triangle23 as t

CLASSES=[0,1,2,3,4,0,6,7,3,2,10,6]


class LogicalRow(unittest.TestCase):
    def setUp(self):
        def sample(i,after):
            return dict(loc=dict(step=8,slot=1,start=0,q=128,row=i,total=7200,
                                 local=i,length=7200,split=False),
                        inputs=["x"]*4,local_sums=["g"]*4,reduced=after)
        self.a=sample(0,"one")
        self.b=sample(600,"two")
        self.r=sample(600,"two")

    def compare(self):
        return t.row(self.a,self.b,self.r,CLASSES)

    def test_strict_witness(self):
        self.assertEqual(self.compare()["finding"],"native_placement_witness")
        self.b["loc"].update(split=True,length=2304,local=192)
        row=self.compare()
        self.assertTrue(row["split_preserves_tree"])
        self.assertEqual(row["finding"],"native_placement_witness")
        self.b["loc"].update(local=0)
        self.assertEqual(self.compare()["finding"],"replay_signature_differs")
        self.assertFalse(self.compare()["split_preserves_tree"])

    def test_no_overclaim(self):
        self.a["loc"].update(row=3000,local=3000)
        self.b["loc"].update(row=0,local=0)
        self.r["loc"].update(row=0,local=0)
        self.assertEqual(self.compare()["finding"],"native_same_tree_ar_differs")
        self.r["loc"]["slot"]+=1
        self.assertEqual(self.compare()["finding"],"replay_placement_differs")
        self.r["loc"]["slot"]-=1
        self.a["inputs"][3]="changed"
        self.assertEqual(self.compare()["finding"],"free_input")
        self.b["local_sums"][0]="changed"
        self.assertEqual(self.compare()["finding"],"same_placement_replay_local_projection")
        self.r["inputs"][1]="changed"
        self.assertEqual(self.compare()["finding"],"same_placement_replay_input")


class ArmAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case=fixture.Replay()
        case.setUp()
        cls.addClassCleanup(case.doCleanups)
        cls.case=case
        # The synthetic fixture uses one native PID, release time and SSE set.
        # Give the additional native arm distinct identities for the three-way audit.
        cls.ctl=deepcopy(case.a)
        root=cls.ctl[0]
        root["pid"]={"pid":32}
        root["release"]=1032
        root["summary"].update(owner="free-native",sse_set_sha256="e"*64)
        cls.ctl[1].update(owner="free-native",trace_sha256="f"*64)

    def test_grid_refusals(self):
        a,b,r=deepcopy((self.ctl,self.case.b,self.case.a))
        with self.assertRaisesRegex(ValueError,"owner reuse"):
            t.grid((r,b,r))
        b[0]["rows"][5]["cached"]=2
        with self.assertRaisesRegex(ValueError,"APC"):
            t.grid((a,b,r))
        b[0]["rows"][5]["cached"]=0
        a[0]["rows"][1]["cached"]=None
        with self.assertRaisesRegex(ValueError,"APC"):
            t.grid((a,b,r))
        for arm in (b,r):
            arm[0]["rows"][1]["cached"]=None
        self.assertEqual(t.grid((a,b,r))[1][0][1],None)
        del r[2]["request-05",0]
        with self.assertRaisesRegex(ValueError,"anchor coverage"):
            t.grid((a,b,r))

    def test_decode_not_explained(self):
        a,b,r=deepcopy((self.ctl,self.case.b,self.case.a))
        a[0]["rows"][8]["ids"][489]=123456
        result=t.summarize((a,b,r),CLASSES,False)
        self.assertEqual(result["counts"]["later"]["requests"],1)
        self.assertEqual(result["counts"]["first"]["requests"],1)
        self.assertEqual(result["counts"]["later"]["later_replay_unresolved"],1)
        self.assertEqual(result["counts"]["first"]["first_replay_unresolved"],1)
        r[0]["rows"]=deepcopy(b[0]["rows"])
        r[1]["records"]=deepcopy(b[1]["records"])
        r[2].update(deepcopy(b[2]))
        for data in r[2].values():
            data["loc"]["split"]=False
        result=t.summarize((a,b,r),CLASSES,True)
        d=result["requests"]["request-06"]
        self.assertEqual(d["free_first_diff"],490)
        self.assertEqual(d["token_scope"],"later_decode_not_observed")
        self.assertFalse(result["causal_attribution"] or result["numerical_gate_passed"])
        private=json.dumps(result)
        self.assertNotIn("123456",private)
        self.assertNotIn(a[1]["records"]["request-06"]["prompt"],private)
        self.assertNotIn(a[1]["records"]["request-06"]["logits"]["sha256"],private)

    def test_rebuild_reports_and_cli(self):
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
                patch.object(t.trees,"load_trees",return_value=CLASSES):
            pb.write_bytes(run(t.p.main,["probe23.py","audit","Bobs",*common,
                "--owner",case.source,"--control",a],True))
            ra.write_bytes(run(t.replay.main,["replay23.py","audit",*common,
                "--owner",case.owner,"--source",case.source],True))
            cmd=["triangle23.py",*common,"--control",a,"--candidate",case.source,"--replay",case.owner,
                 "--report",pb,"--replay-report",ra]
            raw=run(t.main,cmd)
            result=json.loads(raw)
            self.assertEqual(result["counts"]["exact"]["requests"],31)
            self.assertEqual(result["counts"]["warm"]["anchors"],24)
            self.assertFalse(result["replay_exact"])
            self.assertEqual(result["free_audit"],t.digest(pb))
            self.assertEqual(result["replay_audit"],t.digest(ra))
            self.assertEqual(run(t.main,cmd),raw)
            for path in (pb,ra):
                old=path.read_bytes()
                path.write_bytes(old.replace(b'"formal_performance": false',
                                             b'"formal_performance": true',1))
                with self.assertRaisesRegex(ValueError,"receipt drift"):
                    run(t.main,cmd)
                path.write_bytes(old)


if __name__=="__main__":
    unittest.main()
