"""S69 guard rails. Integration tests with synthetic launch and audit records."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import compare64
import state69 as s


class Gate(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.ctx=dict(Aobs="A",Bobs="B")
        self.a=self.root/"tw69-f1a.abcdefgh"
        self.b=self.root/"tw69-f1b.abcdefgh"
        self.go=True
        self.row=True
        self.gate=True
        self.boundary=True
        self.bad_focus=False
        self.diff=None
        (self.root/"Aobs.start").write_bytes(s.encoded(dict(owner=self.a.name)))
        for item in (patch.object(s,"ROOT",self.root),
                     patch.object(s,"reopen",side_effect=self.observed),
                     patch.object(s.s,"profile",side_effect=lambda a,b:{"hidden":{"count":int(self.bad_focus)}}),
                     patch.object(s.f,"compare",side_effect=lambda a,b:{"gates":{"output":True,"events":self.gate}}),
                     patch.object(s.b.cache41,"compare",side_effect=lambda a,b:dict(
                         exact=False,prior_depth_exact=False,differences={"k":1} if self.diff else {})),
                     patch.object(s.b,"first_by_layer",side_effect=lambda *args:self.diff),
                     patch.object(s.read69,"compare",side_effect=lambda a,b:dict(exact=self.boundary)),
                     patch.object(compare64,"compare",side_effect=lambda a,b:dict(exact=self.row))):
            item.start()
            self.addCleanup(item.stop)

    def observed(self,ctx,owner,role):
        self.assertEqual(self.ctx[role],ctx)
        self.assertEqual(owner,self.a if ctx=="A" else self.b)
        return ctx,{},dict(owner=owner.name,depth={"ok":self.go},cache={"prior_depth_exact":False}),{},{}

    def audit(self,role):
        doc=s.audit(self.root,self.ctx,role,self.a if role=="Aobs" else self.b)
        if role=="Aobs":
            (self.root/"Aobs.json").write_bytes(s.encoded(doc))
            (self.root/"Aobs.exit").write_bytes((str(doc["diagnostic_exit"])+"\n").encode())
        return doc

    def test_requires_explained_transition(self):
        self.go=False
        self.assertEqual(self.audit("Aobs")["diagnostic_exit"],2)
        with self.assertRaisesRegex(ValueError,"native proof"):
            self.audit("Bobs")

    def test_no_credit_for_diagnostic(self):
        self.audit("Aobs")
        r=self.audit("Bobs")
        self.assertEqual(r["diagnostic_exit"],0)
        self.assertFalse(r["raw"]["prior_depth_exact"])
        self.assertFalse(any(r[k] for k in ("timing_authorized","formal","numerical_gate_passed","full_state_credit")))

    def test_reject_partial_rows_events_or_sampling(self):
        self.audit("Aobs")
        for key,value in (("row",False),("gate",False),("bad_focus",True),("diff",{"layer":12})):
            with self.subTest(key=key),patch.object(self,key,value):
                self.assertEqual(self.audit("Bobs")["diagnostic_exit"],2)

    def test_no_credit_for_partial_or_mismatched_attention(self):
        self.audit("Aobs")
        for value in (False,None,1):
            with self.subTest(value=value),patch.object(self,"boundary",value):
                result=self.audit("Bobs")
                self.assertEqual(result["diagnostic_exit"],2)
                self.assertIs(result["boundaries"]["exact"],value)

    def test_bad_native_result_blocks_launch(self):
        self.audit("Aobs")
        (self.root/"Aobs.json").write_bytes(s.encoded(dict(diagnostic_exit=0,depth={"ok":False})))
        (self.root/"plan.json").write_bytes(s.encoded({}))
        ctx=NS(h=NS(owner_dir=lambda:self.b))
        with patch.object(s,"pair",return_value=({"Bobs":ctx},{})), \
             patch.object(sys,"argv",["state69.py","run",str(self.root),"Bobs"]), \
             patch.object(s.f.base,"run") as run:
            with self.assertRaisesRegex(ValueError,"A required"):
                s.main()
            run.assert_not_called()
        self.assertFalse((self.root/"Bobs.start").exists())


if __name__=="__main__":
    unittest.main()
