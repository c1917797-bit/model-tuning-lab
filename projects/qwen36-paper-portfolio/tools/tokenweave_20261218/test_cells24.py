"""CPU-only checks of logical and inferred GDN cell positions on the three-arm fixture."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import sys
import unittest
from unittest.mock import patch

import cells24 as m
import test_triangle23 as fixture


class Placement(unittest.TestCase):
    def test_interleaved_and_no_draft_decode(self):
        frame=[("d",65550,2,1),("a",0,64,0),("e",65537,1,0),
               ("f",65699,2,1),("b",0,128,0)]
        a=m.frame_cells(frame,8)
        self.assertEqual(set(a),{"a","b"})
        self.assertEqual(a["a"].observed.offset,2)
        self.assertEqual(a["b"].observed.offset,69)
        self.assertEqual(a["b"].drop_drafted,m.Shape(65,193,2,3,(64,1,128)))
        self.assertEqual(a["b"].drop_decode,m.Shape(64,192,1,2,(64,128)))
        b=m.frame_cells([frame[-1]],9)
        flags=m.flags([a["b"]],[b["b"]])
        self.assertTrue(flags["drop_decode_same_phase_64"])
        self.assertFalse(flags["drop_decode_same_phase_128"])
        self.assertFalse(flags["drop_drafted_same_phase_64"])
        self.assertFalse(flags["drop_decode_same_offsets"])
        self.assertTrue(flags["logical_aligned_128"])
        self.assertFalse(m.flags([a["a"]],[a["a"]])["logical_aligned_128"])
        self.assertTrue(m.flags([a["a"]],[a["a"]])["logical_aligned_64"])

    def test_distinguish_equal_current_and_different_past(self):
        def row(s,left):
            return m.frame_cells(left+[("x",s,128,0)],s//128+1)["x"]
        x,y=row(0,[("prev",0,9,0)]),row(0,[])
        current=row(128,[])
        out=m.flags([x,current],[y,current])
        self.assertTrue(out["drop_drafted_same_current_shape"])
        self.assertFalse(out["drop_drafted_same_shape"])
        self.assertFalse(out["drop_drafted_same_phase_64"])
        pre=row(0,[("spec",65544,2,1)])
        out=m.flags([pre],[y])
        self.assertTrue(out["drop_drafted_same_shape"])
        self.assertFalse(out["observed_same_shape"])

    def test_guard_invalid_mtp(self):
        for row in [("a",0,1,1),("a",65535,2,0),("a",65537,2,0),
                    ("a",65536,1,1),("a",0,88,False),("a",0,9000,0)]:
            with self.assertRaises(ValueError):
                m.frame_cells([row],1)
        with self.assertRaises(ValueError):
            m.frame_cells([("a",0,1,0)]*2,1)


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f=fixture.ArmAudit
        f.setUpClass()
        cls.addClassCleanup(f.doClassCleanups)
        cls.case=f.case
        cls.ctl=f.ctl

    def test_independent_inputs_and_no_future(self):
        a,b=deepcopy(self.ctl),self.case.b
        k=m.KEYS[4]
        a[2][k,7167]["inputs"][3]="changed"
        left=m.collect(a)
        right=m.collect(b)
        pair=m.pair(a,b,left,right)
        row=pair["controls"][k]
        self.assertTrue(row["same_all_chunks"])
        self.assertEqual(row["first_input"]["pos"],7167)
        self.assertEqual(row["first_input"]["ranks"],[3])
        self.assertEqual(row["same_prefix_input_diffs"],[7167])
        self.assertTrue(row["first_input"]["through"]["drop_drafted_same_shape"])
        old,tail=left[k][-2:]
        left[k][-2:]=[m.frame_cells([("p",old.start,old.q-24,0)],old.step)["p"],
                      m.frame_cells([("p",tail.start-24,tail.q+24,0)],tail.step)["p"]]
        pair=m.pair(a,b,left,right)
        self.assertLess(pair["same_through_chunks"]["anchors"],384)
        self.assertEqual(pair["same_through_chunks"]["stages"]["input"],1)
        self.assertEqual(pair["same_all_chunks"]["stages"]["input"],0)
        i=m.KEYS.index(k)
        a[0]["events"][i][7]=a[0]["events"][i][7]._replace(draft="different")
        self.assertIsNone(m.decode_events(a,b,i,7)["draft"])
        self.assertEqual(m.decode_events(a,b,i,8)["draft"],8)
        a[2][k,0]["loc"]["step"]+=1
        with self.assertRaisesRegex(ValueError,"projection step"):
            m.collect(a)

    def test_cli_reopens_both_receipts(self):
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
        t=m.c.triangle
        original=t.p.inspect
        def observed(ctx,owner,role):
            return self.ctl if owner==a and role=="Aobs" else original(ctx,owner,role)
        with patch.object(t.p,"setup",return_value=case.ctx),patch.object(t.p,"inspect",observed), \
                patch.object(t.trees,"load_trees",return_value=fixture.CLASSES):
            pb.write_bytes(run(t.p.main,["probe23.py","audit","Bobs",*common,
                "--owner",case.source,"--control",a],True))
            ra.write_bytes(run(t.replay.main,["replay23.py","audit",*common,
                "--owner",case.owner,"--source",case.source],True))
            cmd=["cells24.py",*common,"--control",a,"--candidate",case.source,"--replay",case.owner,
                 "--report",pb,"--replay-report",ra]
            raw=run(m.main,cmd)
            result=json.loads(raw)
            self.assertEqual(result["source_file"],m.digest(m.__file__))
            self.assertEqual(result["chunks_sha256"],m.digest(m.c.__file__))
            self.assertEqual(result["triangle_sha256"],m.digest(t.__file__))
            self.assertEqual(result["free_audit"],m.digest(pb))
            self.assertEqual(result["replay_audit"],m.digest(ra))
            self.assertFalse(result["gdn_indices_observed"] or result["numerical_gate_passed"])
            for pair in result["pairs"].values():
                self.assertEqual(pair["same_all_chunks"]["anchors"],384)
                self.assertEqual(pair["same_through_chunks"]["through"]["logical_aligned_64"]["yes"],384)
            self.assertEqual(len(result["pairs"]["AB"]["same_first_logits"]),31)
            self.assertEqual(len(result["pairs"]["AR"]["same_first_logits"]),32)
            self.assertNotIn(self.ctl[1]["records"]["request-04"]["prompt"].encode(),raw)
            self.assertNotIn(self.ctl[2]["request-04",0]["inputs"][0].encode(),raw)
            for path in (pb,ra):
                old=path.read_bytes()
                path.write_bytes(old+b" ")
                with self.assertRaisesRegex(ValueError,"receipt drift"):
                    run(m.main,cmd)
                path.write_bytes(old)


if __name__=="__main__":
    unittest.main()
