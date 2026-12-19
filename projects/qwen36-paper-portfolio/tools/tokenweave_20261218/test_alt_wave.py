"""Offline ALT deployment, original-control and verification contracts."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import alt_deploy
import alt_wave as alt
import lean_depth


class TestAltWave(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.helpers = self.root/"pressure02"
        self.helpers.mkdir()
        self.folder = self.root/"tw19altlive"
        original = self.root/"tw19depth6"
        files = lean_depth.render(lean_depth.HERE,lean_depth.HERE/"tw_lean.py",6,6)
        lean_depth.parent().materialize(original,files,True)
        alt_deploy.deploy(original,self.folder,True)
        (self.root/"window.json").write_text("{}")
        self.frozen = self.root/"frozen.json"
        self.frozen.write_text("{}")

    def context(self,length):
        mp = alt.parent.q64.load(self.folder/"mp_run.py",alt.parent.q64.MP)
        h = NS(sha=alt.digest,check=alt.check,BASE="base",EXEC=self.root)
        def command(*args):
            return ["--max-model-len",str(length+512),"--gpu-memory-utilization","0.94"]
        h.command = command
        return NS(scope=self.root,variant=self.folder,variant_pins=alt.variant(self.folder),
                  length=length,mp=mp,h=h,original=[],cap=NS(command=command),
                  baseline="native",pins=dict(prompts="input"),env_sha="env",proof=dict(owner="old"))

    def verified(self,ctx):
        owner = self.root/("verified-"+str(ctx.length))
        root = owner/"candidate"
        (root/"site").mkdir(parents=True)
        pins = {k:ctx.variant_pins[k] for k in alt.parent.TW}
        for name in pins:
            (root/"site"/name).write_bytes((ctx.variant/name).read_bytes())
        plan = dict(arm="B",pins=ctx.pins,base_env_sha=ctx.env_sha,
                    argv=ctx.h.command(),port=1,spec=alt.read(ctx.variant/"verify.json"),
                    plugin_hashes=pins,plugin_env=dict(Q38_WEAVE_MODE="verify"))
        (root/"ENTRY_PLAN.json").write_text(json.dumps(plan))
        (root/"cleanup.json").write_text(json.dumps(dict(pid=77,server_exit=0)))
        (root/"pid.json").write_text(json.dumps(dict(pid=77)))
        (owner/"exit_code").write_text("0")
        (owner/"SHA256SUMS").write_text(alt.digest(owner/"exit_code")+"  exit_code\n")
        receipt = dict(owner=owner.name,mode="verify")
        if ctx.length==32768:
            path = ctx.variant/"tw19-av32.json"
            path.write_text("{}")
            receipt.update(report_sha256=alt.digest(path),true_same_input_check=True,pins=pins,
                           eligible_steps=68,boundary_checks=51408,selected_rows=[7170,7172])
            audit = ctx.variant/"tw19-av32-audit.json"
        else:
            receipt.update(plugin_hashes=pins,prompts_sha="input",
                           B=dict(eligible_steps=274,selected_rows={"7188":260,"7314":14}),
                           workers=dict(same_input_boundary_checks=207144,observed_steps_per_rank=274))
            audit = ctx.variant/"tw19-av64.json"
        audit.write_text(json.dumps(receipt))
        return owner,receipt,audit

    def test_variant_and_b_only(self):
        self.assertEqual(alt.digest(self.folder/"LEAN_VARIANT.json"),alt.ALT)
        for length in (32768,65536):
            ctx = self.context(length)
            with self.assertRaises(ValueError):
                alt.spec("Aobs",length)
            ctx.mp = NS(stage=alt.parent.private(ctx.mp.stage,HERE=alt.parent.Sources(ctx.variant)))
            root = self.root/str(length)
            root.mkdir()
            plan,tree = alt.expected(ctx,root,"Bobs",1)
            env,pins = ctx.mp.stage(ctx.h,root,plan["spec"])
            alt.parent.q64.check_site(root,tree)
            self.assertEqual(plan["reused_control"],alt.CONTROLS[length][0])
            self.assertEqual(plan["alt_source"],alt.ALT)
            self.assertEqual(plan["launcher_sha"],alt.digest(alt.__file__))
            self.assertEqual(plan["plugin_env"],env)
            self.assertEqual(plan["plugin_hashes"],pins)
            self.assertEqual(plan["spec"]["plugins"][:-1],
                             alt.parent.wave.spec("Aobs",length)["plugins"])
            for name in ("tw_live.py","tw_lean.py"):
                self.assertEqual(pins[name],alt.digest(self.folder/name))
                self.assertNotEqual(pins[name],alt.digest(self.root/"tw19depth6"/name))
            self.assertEqual(env["Q38_WEAVE_MODE"],"measure")
        (self.folder/"tw_live.py").write_text("other")
        with self.assertRaisesRegex(ValueError,"ALT drift"):
            alt.variant(self.folder)

    def test_control_uses_original_auditor_and_pinned_report(self):
        for length,auditor in ((32768,alt.base),(65536,alt.depth)):
            ctx = self.context(length)
            owner,relative,_ = alt.CONTROLS[length]
            path = self.root/relative
            path.parent.mkdir()
            original = dict(summary=dict(owner=owner,distribution={1:5}))
            path.write_text(json.dumps(dict(Aobs=original["summary"])))
            anchor = (owner,relative,alt.digest(path))
            with patch.dict(alt.CONTROLS,{length:anchor}),patch.object(auditor,"audit",
                       return_value=original) as audit:
                self.assertIs(alt.control(ctx,self.root),original)
                self.assertEqual(audit.call_args.args[1:],(ctx.scope/owner,"Aobs"))
                if length==65536:
                    self.assertEqual(audit.call_args.args[0].variant,self.root/"tw19depth6")
                    self.assertEqual(ctx.variant,self.folder)
                original["summary"]["distribution"][1] = 4
                with self.assertRaisesRegex(ValueError,"reopened control"):
                    alt.control(ctx,self.root)
                path.write_bytes(path.read_bytes()+b" ")
                with self.assertRaisesRegex(ValueError,"report drift"):
                    alt.control(ctx,self.root)

    def test_both_verification_replays_and_owner_drift(self):
        for length in (32768,65536):
            ctx = self.context(length)
            owner,receipt,path = self.verified(ctx)
            frozen = self.frozen if length==65536 else None
            with patch.object(alt,"replay",return_value=receipt) as replay:
                proof = alt.verify(ctx,owner,self.helpers,frozen)
                self.assertTrue(proof["coverage_only"])
                self.assertEqual(proof["prior_boundary_checks"],proof["eligible_steps"]*756)
                cmd = replay.call_args.args[1]
                self.assertEqual(cmd[0].name,"audit_live.py" if length==32768 else "q64_live.py")
                self.assertIn(owner,cmd)
                path.write_text("{}")
                with self.assertRaisesRegex(ValueError,"verification mismatch"):
                    alt.verify(ctx,owner,self.helpers,frozen)
                for field,bad in (("owner","other-owner"),("mode","measure")):
                    changed = dict(receipt,**{field:bad})
                    path.write_text(json.dumps(changed))
                    replay.return_value = changed
                    with self.assertRaisesRegex(ValueError,"incomplete ALT boundaries"):
                        alt.verify(ctx,owner,self.helpers,frozen)
                if length==32768:
                    receipt["boundary_checks"] -= 1
                else:
                    receipt["workers"]["same_input_boundary_checks"] -= 1
                replay.return_value = receipt
                path.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError,"incomplete ALT boundaries"):
                    alt.verify(ctx,owner,self.helpers,frozen)
                (owner/"candidate/site/tw_live.py").write_text("replaced")
                with self.assertRaisesRegex(ValueError,"stage mismatch"):
                    alt.verify(ctx,owner,self.helpers,frozen)

    def test_launch_always_goes_through_setup(self):
        for length in (32768,65536):
            ctx = self.context(length)
            argv = ["alt_wave.py","run",str(length),"--helpers",str(self.helpers),
                    "--verified",str(self.root/"verified")]
            if length==65536:
                argv += ["--frozen",str(self.frozen)]
            with patch.object(sys,"argv",argv),patch.object(alt.parent.base,"setup",return_value=ctx), \
                    patch.object(alt,"control",return_value={}) as control, \
                    patch.object(alt,"verify",return_value=ctx.proof) as verify,patch.object(alt,"run") as run:
                alt.main()
                control.assert_called_once()
                verify.assert_called_once()
                run.assert_called_once_with(ctx,"Bobs")
                run.reset_mock()
                verify.side_effect = ValueError("invalid coverage")
                with self.assertRaisesRegex(ValueError,"invalid coverage"):
                    alt.main()
                run.assert_not_called()

    def test_reject_incomplete_coverage_with_machine_readable_report(self):
        ctx = self.context(32768)
        argv = ["alt_wave.py","audit","32768","--helpers",str(self.helpers),
                "--verified",str(self.root/"verified"),"--owner",str(self.root)]
        report = {"rows_without_prior_coverage":[7188]}
        out = io.StringIO()
        with patch.object(sys,"argv",argv),patch.object(alt,"setup",return_value=(ctx,{})), \
                patch.object(alt,"audit",return_value=report),contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as exc:
                alt.main()
        self.assertEqual(exc.exception.code,2)
        self.assertEqual(json.loads(out.getvalue()),report)


if __name__=="__main__":
    unittest.main()
