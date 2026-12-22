"""S42 offline verification on deterministic CPU fixtures."""
from contextlib import redirect_stdout
from contextlib import ExitStack
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import check_free47 as audit
import free42 as f
import geometry27 as g
import q32native27 as q
import test_geometry27 as fixture


class TestPair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arm,focus = fixture.make()
        cls.prompts = [[i] for i in range(34)]
        keys = [f.OBS.token_hash(p) for p in cls.prompts]
        for frame in arm["layout"]:
            for row in frame:
                row[0] = keys[row[0]]
        for k,r in enumerate(focus):
            r.update(choice=f.OBS.token_hash([7]),prefix=f.OBS.token_hash([7]*k),
                     dtype="torch.float32",width=1024)
        cls.reference = NS(arm=arm,focus=focus)
        cls.prior = dict(owner="prior",verified_steps=68,same_input_checks=51408,
                         actual_input_checks=51408,verified_direct=13440,
                         verification_only=True,prior_free_measured_exact=23)

    def setUp(self):
        self.a,self.b = self.reference,deepcopy(self.reference)
        for i,v in enumerate((self.a,self.b)):
            arm = v.arm
            arm.update(pid=i,release=100+i)
            arm["summary"].update(sse_set_sha256=str(i),owner="observed"+str(i))
            v.info = dict(first_seen_worker=f.KEYS[2:],network=dict(sockets=32),
                          frames_per_rank=[len(arm["layout"])]*4,mixed_steps=1)
        self.b.info["coverage"] = dict(prior_complete=True,prior_owner="prior",direct_calls=13440,
                                       missing=[],unverified_shape_layers=0,
                                       observed_projection_steps_per_rank=1)

    def study(self):
        doc = f.verdict(self.a,self.b)
        return audit.summarize(f,g,q,self.a,self.b,self.prompts,self.prior,doc)

    def test_exact_is_redacted_and_diagnostic(self):
        d = self.study()
        self.assertEqual(d["diagnostic_exit"],0)
        self.assertTrue(all(d["additional_gates"].values()))
        self.assertEqual(d["focus"]["scan"]["comparable_rows"],512)
        self.assertEqual(d["alignment"]["matched_outputs"],17408)
        self.assertEqual(d["arms"]["Aobs"]["measured_context_rows"],532480)
        self.assertFalse(any(d[k] for k in ("formal","performance_credit","full_state_credit",
                                             "numerical_gate_passed","cache_state_checked")))
        text = json.dumps(d)
        self.assertNotRegex(text,"[a-f0-9]{64}|private|raw_top|raw_second|raw_gap")
        self.assertTrue(all(v is None for v in d["first_by_field"].values()))

    def test_silent_hidden_drift_and_later_logits(self):
        self.b.focus[505]["hidden"]="private"
        self.b.focus[506]["logits"]="x"*64
        d = self.study()
        self.assertEqual(d["diagnostic_exit"],2)
        self.assertEqual(d["alignment"]["matched_outputs"],17408)
        self.assertEqual(d["focus"]["first_fields"]["hidden"],506)
        self.assertEqual(d["focus"]["scan"]["prefix"]["logits"]["first"],507)
        self.assertNotIn("private",json.dumps(d))

    def test_top_only_extra_gate(self):
        self.b.focus[100]["top"][1][1]=3.
        self.b.focus[100]["gap"]=2.
        d = self.study()
        self.assertEqual(d["original_exit"],0)
        self.assertEqual(d["diagnostic_exit"],2)
        self.assertFalse(d["additional_gates"]["all_target_rows"])
        self.assertEqual(d["focus"]["first_fields"]["top"],101)

    def test_outside_shared_prefix(self):
        self.b.arm["rows"][2]["ids"][3]=9916989
        self.b.focus[505]["hidden"]="x"*64
        d = self.study()
        self.assertEqual(d["diagnostic_exit"],2)
        self.assertEqual(d["first_by_field"]["output"]["position"],4)
        self.assertEqual(d["focus"]["scan"]["comparable_rows"],0)
        self.assertEqual(d["focus"]["scan"]["prefix"]["hidden"]["count"],0)
        self.assertNotIn("9916989",json.dumps(d))

    def test_shift_and_early_draft(self):
        self.b.arm["layout"][0][0][2]-=1
        e = self.b.arm["events"][3]
        e[3]=e[3]._replace(draft="draft_private")
        result = self.study()
        self.assertEqual(result["first_layout"]["step"],1)
        self.assertTrue(result["first_layout"]["same_members"])
        self.assertEqual(result["first_by_field"]["draft"]["request"],"request-01")
        self.assertEqual(result["focus"]["scan"]["matched_through_step"],0)
        self.assertNotIn("draft_private",json.dumps(result))

    def test_reject_apc_or_prior_drift(self):
        self.b.arm["rows"][2]["cached"]=0
        with self.assertRaises(ValueError):
            self.study()
        self.b.arm["rows"][2]["cached"]=16128
        with patch.dict(self.prior,verified_direct=13439),self.assertRaises(ValueError):
            self.study()

    def test_read_only_recheck_reconstructs_both_sealed_outputs(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            scope = Path(tmp).resolve()
            d = scope/"base"
            n,old,h = d/audit.N,d/"tw19wd",d/"pressure02"
            for path in (n/"relay42",old,h):
                path.mkdir(parents=True)
            for module in (f,f.pump,q,g):
                src = Path(module.__file__)
                target = (n if module in (f,f.pump) else old)/src.name
                target.write_bytes(src.read_bytes().replace(b"\r\n",b"\n"))
                stack.enter_context(patch.object(module,"__file__",str(target)))
            launch = n/"launch.sha256"
            launch.write_bytes((audit.READERS["free42.py"]+"  free42.py\n").encode())
            stack.enter_context(patch.object(audit,"LAUNCH",audit.file_sha(launch)))
            stack.enter_context(patch.object(f,"HERE",n))
            samples = dict(Aobs=self.a,Bobs=self.b)
            ctx = NS(baseline="baseline",scope=scope,env_sha="env",sources42={},prior=self.prior,
                     prompts=self.prompts,rendered={"tw_observe.py":"synthetic"})
            stack.enter_context(patch.object(f,"setup",return_value=ctx))
            stack.enter_context(patch.object(f,"observed",side_effect=lambda x,y,z:samples[z]))
            for role,name in audit.OWNERS.items():
                owner = scope/name
                owner.mkdir()
                (owner/"exit_code").write_bytes(b"0\n")
                (owner/"SHA256SUMS").write_bytes((audit.file_sha(owner/"exit_code")+"  exit_code\n").encode())
                f.path(role,"start").write_bytes(f.start(ctx,role,owner))
                result = f.finalize(h,ctx,role,owner)
                tag = name.split(".")[0]
                (n/(tag+"-audit.json")).write_bytes(f.encoded(result))
                (n/(tag+"-exit")).write_bytes(b"0\n")
            (n/"relay42"/"exit").write_bytes(b"0\n")
            original = {p:audit.file_sha(p) for p in scope.rglob("*") if p.is_file()}
            reopened = audit.reopen(h)
            self.assertEqual(reopened[-2],result["report"])
            self.assertEqual(original,{p:audit.file_sha(p) for p in scope.rglob("*") if p.is_file()})
            (n/(tag+"-audit.json")).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"original relay output"):
                audit.reopen(h)


class TerminalTests(unittest.TestCase):
    def test_owners_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            n = d/"D"/audit.N
            (n/"relay42").mkdir(parents=True)
            with self.assertRaises(ValueError):
                audit.terminal(n)
            (n/"relay42"/"exit").write_bytes(b"2\n")
            for role,owner in audit.OWNERS.items():
                (d/owner).mkdir()
                (d/owner/"exit_code").write_bytes(b"0\n")
                (n/("free42-"+role+".start")).write_text(json.dumps(dict(owner=owner)))
                (n/(owner.split(".")[0]+"-exit")).write_bytes(b"0" if role=="Aobs" else b"2")
            self.assertEqual(audit.terminal(n),2)
            (n/"relay42"/"exit").write_bytes(b"0")
            with self.assertRaises(ValueError):
                audit.terminal(n)

    def test_digest_and_redacted_failure(self):
        for name,value in audit.READERS.items():
            data = (Path(__file__).parent/name).read_bytes().replace(b"\r\n",b"\n")
            self.assertEqual(audit.sha256(data).hexdigest(),value)
        output = StringIO()
        with patch("sys.argv",["check_free47.py","--helpers","missing"]),patch.object(
                audit,"reopen",side_effect=ValueError("private")),redirect_stdout(output):
            self.assertEqual(audit.main(),1)
        self.assertNotIn("private",output.getvalue())
        self.assertFalse(json.loads(output.getvalue())["complete"])


if __name__=="__main__":
    unittest.main()
