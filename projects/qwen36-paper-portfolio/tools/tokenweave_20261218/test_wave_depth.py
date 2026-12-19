"""Offline Q64 depth deployment, row coverage and load identity tests."""
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import json
import unittest
from unittest.mock import patch

import lean_depth
import audit_wave_depth as audit
import wave_depth_entry as entry


def deploy(folder):
    files = lean_depth.render(entry.HERE,entry.HERE/"tw_lean.py",6,6)
    folder.mkdir()
    for name,value in files.items():
        (folder/name).write_bytes(value)


class DepthAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root/"tw19depth6"
        deploy(self.folder)
        (self.root/"window.json").write_text("{}")
        mp = entry.q64.load(self.folder/"mp_run.py",entry.q64.MP)
        h = NS(sha=entry.digest,check=entry.check,BASE="base",EXEC=entry.HERE)
        h.command = lambda *a: ["--gpu-memory-utilization","0.94","--max-model-len","66048"]
        cap = NS(command=lambda h,*args:h.command())
        ctx = NS(h=h,mp=mp,length=65536,original=[],pins={},env_sha="env",
                 baseline="old",scope=self.root,cap=cap)
        self.ctx = entry.configure(ctx,self.folder)

    def test_paired_sites_unchanged(self):
        before = entry.variant(self.folder)
        plans = {}
        for role in ("Aobs","Bobs"):
            root = self.root/role
            root.mkdir()
            plan,files = entry.expected(self.ctx,root,role,1)
            env,pins = self.ctx.mp.stage(self.ctx.h,root,plan["spec"])
            entry.q64.check_site(root,files)
            self.assertEqual((env,pins),(plan["plugin_env"],plan["plugin_hashes"]))
            self.assertEqual(set(pins),set(entry.COMMON).union(entry.TW if role=="Bobs" else ()))
            self.assertEqual(plan["launcher_sha"],entry.digest(entry.__file__))
            self.assertEqual("Q38_WEAVE_MODE" in env,role=="Bobs")
            self.assertNotIn("Q38_LAYOUT",env)
            self.assertEqual(env["Q38_WAVE"],str(root/"q38_wave"))
            if role=="Bobs":
                self.assertEqual(pins["tw_live.py"],before["tw_live.py"])
                self.assertEqual(pins["tw_lean.py"],before["tw_lean.py"])
            plans[role] = plan
        self.assertEqual(plans["Aobs"]["argv"],plans["Bobs"]["argv"])
        self.assertEqual(before,entry.variant(self.folder))
        self.assertEqual(plans["Aobs"]["spec"]["plugins"],plans["Bobs"]["spec"]["plugins"][:-1])

    def test_reject_manifest_or_worker_drift(self):
        with self.assertRaises(ValueError):
            entry.spec("Bobs",32768)
        (self.folder/"tw_lean.py").write_text("different")
        with self.assertRaises(ValueError):
            entry.variant(self.folder)
        (self.folder/"LEAN_VARIANT.json").write_text("{}")
        with self.assertRaises(ValueError):
            entry.variant(self.folder)

    def test_real_inspector_requires_correct_depth_pins(self):
        inspector = audit.implementation(self.ctx)
        sub = self.root/"q38_weave"
        sub.mkdir()
        pins = {k:self.ctx.variant_pins[k] for k in entry.TW}
        for rank in range(4):
            path = sub/f"rank-{rank}.jsonl"
            head = dict(rank=rank,physical=rank+2,pid=rank+1,source=pins["tw_live.py"],
                        core=pins["tw_lean.py"],capture=pins["tw_capture.py"],verify=True,
                        restore="select",reference=pins["tw_stream.py"],buffers=6)
            rows = [head]+[dict(step=i,n=n,k=((n+23)//24)*12,calls=63,checks=189,failed=[])
                           for i,n in enumerate(audit.ROWS,1)]
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        result = inspector.inspect_workers(self.root,pins,audit.ROWS,"verify")
        self.assertEqual(result["same_input_boundary_checks"],1512)
        head["buffers"] = 11
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaises(ValueError):
            inspector.inspect_workers(self.root,pins,audit.ROWS,"verify")

    def test_full_steps_and_two_additional_shapes(self):
        dec = [[i,65536,2,1] for i in range(11)]
        mixed = [[[11,0,n-20,0]]+dec[:10] for n in audit.ROWS]
        frames = [dec[:1],*mixed,dec[:10],dec]
        steps = [(1,7168,10,20),(1,7294,10,20),(0,0,10,20),(0,0,11,22)]
        out = audit.geometry(frames,steps,4)
        self.assertEqual(out["sampler_peak"],11)
        self.assertEqual(out["pure_decode_widths"],{10:1,11:1})
        self.assertEqual(out["new_rows"],{7188:1,7314:1})
        steps[0] = (1,7167,10,20)
        with self.assertRaises(ValueError):
            audit.geometry(frames,steps,4)

    def test_workspace_budget(self):
        self.assertEqual(audit.reserve("","Aobs")["observed"],[])
        log = "weave-stream-workspace "+str(8064*5120*2*6)
        self.assertEqual(audit.reserve(log,"Bobs")["observed"],[audit.RESERVE])
        for log,arm in [(log,"Aobs"),("","Bobs"),("weave-stream-workspace 11","Bobs")]:
            with self.assertRaises(ValueError):
                audit.reserve(log,arm)
        self.ctx.h.command = lambda: ["--gpu-memory-utilization","0.95","--max-model-len","66048"]
        with self.assertRaises(ValueError):
            entry.expected(self.ctx,self.root/"Bobs","Bobs",1)

    def test_prior_coverage_only(self):
        path = self.folder/"tw19-dv64.json"
        pins = {k:self.ctx.variant_pins[k] for k in entry.TW}
        stats = dict(pressure=dict(running_peak_sampled=11),eligible_steps=274,
                     selected_rows={"7188":106,"7314":14,"7170":154})
        report = dict(owner=audit.VERIFY_OWNER,mode="verify",plugin_hashes=pins,
                      prompts_sha=audit.original.FROZEN,B=stats,workers=dict(
                          observed_steps_per_rank=274,same_input_boundary_checks=207144))
        path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            audit.proof(self.ctx)
        with patch.object(audit,"digest",return_value=audit.VERIFY_PIN):
            data = audit.proof(self.ctx)
            self.assertTrue(data["coverage_only"])
            self.assertFalse(data["raw_reopened"])
            self.assertEqual(data["new_rows"],{7188:106,7314:14})
            stats["selected_rows"].update({"7188":105,"7314":15})
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                audit.proof(self.ctx)


if __name__=="__main__":
    unittest.main()
