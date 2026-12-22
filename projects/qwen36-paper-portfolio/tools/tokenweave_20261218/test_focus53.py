"""CPU-only S53 controls. Local temporary synthetic receipts, no service."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import focus53 as s
import free52 as z


def data():
    x = [{"hidden":"private_h","logits":"private_l","top":"private_top","role":"accepted",
          "prefix":"private_prefix","draft":"private_draft","choice":"private_choice"}
         for _ in range(512)]
    old = deepcopy(x)
    for i in range(494,512):
        old[i].update(hidden="hidden_old",logits="logits_old")
        if i>=498:
            old[i]["top"]="private_top2"
    return x,old,deepcopy(x)


def compare(a,b,x):
    return {"old_B_vs_A":s.profile(a,b),"new_B_vs_A":s.profile(a,x),"new_B_vs_old_B":s.profile(b,x)}


def aligned():
    previous = dict(diagnostic_exit=2,first_layout=None,alignment=dict(matched_outputs=17408),
                    focus=dict(scan=dict(comparable_rows=512)))
    events = {k:dict.fromkeys(z.f.FIELDS,n) for k,n in (("warm_matches",1024),("measured_matches",16384))}
    native = dict(diagnostic_exit=0,original_gates=dict(events=True),additional_gates=dict(all_target_rows=True),
                  first_layout=None,first_by_field={},arms={},focus=dict(scan=dict(comparable_rows=512,
                  matched_through_step=849),first_fields={},prefill={}),alignment=dict(events=events,
                  first_worker_rank_difference=None,matched_outputs=17408,measured_exact=32,warm_exact=2))
    positions = {k:{"495":s.point(495),"506":s.point(506)} for k in ("A","old_B","new_B")}
    ext = dict(complete=True,ranks=[dict(rank=r,physical=r+2,steps=[822],score_calls=16) for r in range(4)],
               eligible=[822],steps=[822],score_calls=64,nonfinite=[],
               focus={k:dict(step=p["step"],slot=11,flat=22,covered=k=="495",slot11_primary=k=="495")
                      for k,p in positions["new_B"].items()})
    return previous,dict(**s.LIMITS,native=native,extension=ext),positions


class Focus(unittest.TestCase):
    def setUp(self):
        self.rows = data()
        self.prev,self.doc,self.points = aligned()

    def judge(self,status=0):
        out = s.decide(self.prev,self.doc,self.points,compare(*self.rows),status)
        self.assertNotRegex(json.dumps(out),"private|hidden_old|logits_old")
        self.assertFalse(any(out[k] for k in ("formal","lossless_credit","numerical_gate_passed",
                                               "timing_authorized","causal_attribution","full_state_credit")))
        return out

    def test_exact_on_one_observed_trajectory(self):
        out = self.judge()
        self.assertTrue(out["observed_recovery"])
        self.assertTrue(out["focus"]["direct_495_hit"] and out["focus"]["downstream_506"])
        self.assertEqual(out["diagnostic_exit"],0)
        self.assertEqual(out["focus"]["differences"]["new_B_vs_old_B"]["logits"]["count"],18)
        self.assertEqual(out["coverage"]["score_calls"],64)

    def test_moved_layout_is_reported_despite_equal_output(self):
        n = self.doc["native"]
        n.update(diagnostic_exit=2,first_layout=dict(step=521,slot=3))
        n["focus"]["scan"].update(comparable_rows=0,matched_through_step=520)
        n["alignment"]["first_worker_rank_difference"]=4
        self.points["new_B"]["495"]["step"]=819
        ext = self.doc["extension"]
        ext["focus"]["495"]["step"]=819
        for r in ext["ranks"]:
            r["steps"]=[819]
        ext.update(eligible=[819],steps=[819])
        out = self.judge(2)
        self.assertEqual(out["matched_outputs"],17408)
        self.assertEqual(out["first_layout"]["step"],521)
        self.assertEqual(out["diagnostic_exit"],2)
        self.assertFalse(out["focus"]["direct_495_hit"] or out["focus"]["comparable_495"])
        self.assertFalse(out["observed_recovery"])

    def test_partial_or_misdirected_coverage(self):
        ext = self.doc["extension"]
        ext["ranks"][-1].update(score_calls=0,steps=[])
        ext.update(steps=[],score_calls=48,complete=False)
        ext["focus"]["495"].update(covered=False,slot11_primary=False)
        out = self.judge(2)
        self.assertFalse(out["observed_recovery"] or out["focus"]["direct_495_hit"])
        ext["complete"]=True
        with self.assertRaises(ValueError):
            self.judge()
        self.setUp()
        self.doc["extension"]["focus"]["506"].update(covered=True)
        with self.assertRaises(ValueError):
            self.judge()

    def test_nonfinite_or_wrong_origin(self):
        self.doc["extension"].update(complete=False,nonfinite=[dict(rank=2,step=822,layer=3)])
        self.assertFalse(self.judge(2)["focus"]["direct_495_hit"])
        self.rows[1][493]["hidden"]="private_other"
        with self.assertRaisesRegex(ValueError,"origin"):
            self.judge(2)

    def test_downstream_divergence(self):
        self.doc["native"]["diagnostic_exit"]=2
        self.rows[2][505]["logits"]="private_error"
        out = self.judge(2)
        self.assertTrue(out["focus"]["direct_495_hit"])
        self.assertFalse(out["observed_recovery"])
        self.assertEqual(out["focus"]["differences"]["new_B_vs_A"]["logits"]["first"],506)


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.owner = base/"tw52-b1.ABC123"
        self.owner.mkdir()
        self.j = base/"D"/s.STAGE
        self.relay = self.j/"relay52"
        self.relay.mkdir(parents=True)
        self.h = base/"D"/"pressure02"
        self.h.mkdir()
        (self.relay/"identity").write_bytes(b" ".join(s.RELAY))
        (self.relay/"exit").write_bytes(b"0\n")
        (self.j/"audit-exit").write_bytes(b"0\n")
        (self.owner/"exit_code").write_bytes(b"0\n")
        (self.owner/"SHA256SUMS").write_bytes(b"mock")
        (self.j/"start").write_bytes(z.encoded(dict(owner=self.owner.name)))
        (self.j/"audit.json").write_bytes(b"mock")
        (self.j/"evidence").write_bytes(b"mock")
        self.sign()

    def sign(self):
        paths = (self.owner/"SHA256SUMS",self.j/"start",self.j/"audit.json",self.j/"evidence")
        (self.relay/"log").write_text("".join(s.sha(p)+"  "+p.name+"\n" for p in paths))

    def test_no_repair_before_or_after_close(self):
        self.assertEqual(s.terminal(self.j)[:2],(self.owner,0))
        for file in (self.relay/"exit",self.relay/"identity",self.j/"audit-exit",self.owner/"exit_code",
                     self.j/"evidence",self.j/"audit.json",self.owner/"SHA256SUMS",self.j/"start"):
            original = file.read_bytes()
            file.write_bytes(b"99\n")
            with self.assertRaises((ValueError,TypeError)):
                s.terminal(self.j)
            file.write_bytes(original)
        (self.j/"evidence").unlink()
        with self.assertRaises(ValueError):
            s.checked_once(self.j/"evidence",b"data")
        self.assertFalse((self.j/"evidence").exists())

    def test_full_reaudit_uses_original_entry_and_sealed_plans(self):
        prior,doc,positions = aligned()
        a,b,x = [NS(focus=v,arm={}) for v in data()]
        ctx = NS(scope=self.owner.parent,prompts=[],prior={},env_sha="env")
        g,n=NS(),NS()
        frozen = (z.f,g,n,a,b,ctx,{},dict(reader="file"))
        proof=self.j.parent/s.PROOF
        result=proof/s.RESULT47
        result.parent.mkdir(parents=True)
        result.write_bytes(z.encoded(dict(prior,file_sha256=frozen[-1])))
        (self.j/"plan.json").write_bytes(z.encoded({}))
        with ExitStack() as st:
            def mock(obj,k,v):
                return st.enter_context(patch.object(obj,k,v))
            for obj,k,v in ((s,"PINS",{"plan.json":s.sha(self.j/"plan.json")}),(s,"S47",s.sha(result)),
                            (z,"ROOT",self.j),(z,"__file__",str(self.j/"free52.py")),
                            (z.old,"__file__",str(proof/"check_free47.py")),
                            (z,"setup",lambda h:ctx),(z,"frozen",lambda c:{}),
                            (z.f,"check_list",lambda *a,**kw:None),
                            (z.f,"inventory",lambda owner:b"mock"),(z,"read",lambda *args:x),
                            (z.f,"start",lambda *args:(self.j/"start").read_bytes()),
                            (z.lse52,"extract",lambda *args:doc["extension"]),
                            (z.old,"reopen",lambda h:frozen),(z.f,"verdict",lambda *args:None),
                            (z.old,"summarize",lambda *args:deepcopy(prior if args[4] is b else doc["native"])),
                            (z.old,"coordinates",lambda g,v,i:s.point(i)),(z.f,"compare",lambda *args:{})):
                mock(obj,k,v)
            # Build the same original document the new reader must exactly reproduce.
            (self.j/"audit.json").write_bytes(z.encoded(z.audit(self.h,ctx,self.owner)))
            self.sign()
            with patch.object(z,"once",side_effect=AssertionError("write attempt")):
                out=s.inspect(self.h)
            self.assertTrue(out["observed_recovery"])
            (self.j/"audit.json").write_bytes(b"{}")
            self.sign()
            with self.assertRaisesRegex(ValueError,"inventory mismatch"):
                s.inspect(self.h)


if __name__=="__main__":
    unittest.main()
