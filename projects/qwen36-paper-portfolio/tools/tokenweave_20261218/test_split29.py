"""Exercise the actual strict conjunction without launching a model."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import split29 as m


class Split(unittest.TestCase):
    def test_bad_arm_rejected_before_io(self):
        for name in ("", "A", "AP", "H"):
            with self.assertRaises(Exception):
                m.prepare(Path("/not-a-model"), name)

    def test_pure_control_is_not_the_candidate(self):
        self.assertEqual(len(set(m.RECEIPTS.values())), 3)
        self.assertTrue(all(len(v)==64 for v in m.RECEIPTS.values()))
        self.assertNotEqual(m.NATIVE, m.COMBO)

    def test_gate_requires_both_references_and_verified_coverage(self):
        for passed, result in (([True,False,True,True],False), ([False,True,False,True],False),
                               ([True,True,True,False],False), ([False,True,True,True],True)):
            f,r,r2,coverage=passed
            info={"prior_coverage":coverage}
            ctx=NS(scope=Path("/source"),binding={})
            job=NS(native=ctx,ctx=ctx,side="C",data=({}, {}, []))
            with patch.object(m,"read_current",return_value=({"summary":{}},[],info)), \
                 patch.object(m.o,"native_inspect",return_value={}), \
                 patch.object(m.f,"read_trace",return_value=([],{})), \
                 patch.object(m,"compare",side_effect=[{"strict":x} for x in (f,r,r2)]):
                audit=m.audit(job,Path("/source/new"))
                self.assertEqual(audit["ordered_exact"],result)
                self.assertFalse(audit["formal"] or audit["free"])

    def test_token_match_cannot_hide_logit_drift(self):
        a=[dict(hidden="x",logits="y") for _ in range(512)]
        b=[dict(v) for v in a]
        b[505]["logits"]="changed"
        value=dict(gates={"complete_http":True,"all_target_rows":False},
                   alignment={"http":{"measured_exact":32},"measured_matches":{}},
                   first_id=None,scan={},first_fields={"logits":506})
        with patch.object(m.n,"comparison",return_value=value):
            r=m.compare(None,None,a,b)
        self.assertFalse(r["strict"])
        self.assertEqual(r["changed"],[506])


if __name__=="__main__":
    unittest.main()
