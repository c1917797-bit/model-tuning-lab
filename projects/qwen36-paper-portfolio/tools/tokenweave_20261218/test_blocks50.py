"""Offline S50 tests. The synthetic rows carry no model credit."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import blocks50 as c
import test_observe41 as old

o = c.s41


def series(n):
    return [1-x/(n-1) for x in range(1,80)]


def logs(root, n, tokens, override):
    root.mkdir(exist_ok=True)
    (root/"server.stdout").write_text(
        f"NPU KV cache size: {tokens:,} tokens, Maximum concurrency for 66,048 tokens\n")
    (root/"server.stderr").write_text(
        f"Overriding num_gpu_blocks=924 with num_gpu_blocks_override={n}\n" if override else "")
    (root/"capacity.jsonl").write_text("".join(
        json.dumps({"values":{"kv_cache_usage_perc":x}})+"\n" for x in series(n)))
    (root/"ENTRY_PLAN.json").write_text(json.dumps(
        {"argv": ["serve"] + ([c.OPTION,str(n)] if override else [])}))


class TestBlocks(unittest.TestCase):
    def test_pool(self):
        for n,t in ((892,709817),(924,735281),(893,710612)):
            got=c.resolve(series(n),t)
            self.assertEqual((got["blocks"],got["per_request"]),(n,83))

    def test_bad_evidence(self):
        for seq,t in (([0.0]*30,c.TARGET),(series(893),c.TARGET),
                      (series(892)+[float("nan")],c.TARGET),
                      (series(892),709818),(series(892)+[0.5],c.TARGET)):
            with self.assertRaises(ValueError):
                c.resolve(seq,t)

    def test_override_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"Aobs"
            logs(root,892,709817,True)
            self.assertEqual(c.evidence(root,True)["log_overrides"],[[924,892]])
            for bad in ("","Overriding num_gpu_blocks=891 with num_gpu_blocks_override=892",
                        "Overriding num_gpu_blocks=924 with num_gpu_blocks_override=893"):
                (root/"server.stderr").write_text(bad)
                with self.assertRaises(ValueError):
                    c.evidence(root,True)

    def test_only_ordered_arm_argv_changes(self):
        import test_observe38 as fixture
        api = o.derive(old.EXT, old.PINS)
        fixture.Staging.setUpClass()
        self.addCleanup(fixture.Staging.doClassCleanups)
        case = fixture.Staging()
        self.addCleanup(case.doCleanups)
        with patch.object(o.parent, "render", api.render):
            case.setUp()
        ctx = case.ctx
        owner = ctx.scope/c.B
        owner.mkdir()
        logs(owner/"Bobs",892,c.TARGET,False)
        keys = o.parent.z.OBS.fc.KEYS
        order = [0,1] + list(reversed(range(2,34)))
        seq = [o.parent.z.OBS.token_hash(ctx.prompts[i]) for i in order]
        summary = dict(plan_sha256="plan",layout_sha256="layout",
                       first_seen_worker=[keys[i] for i in order[2:]])
        arm = dict(layout=[[[s,0,1,0]] for s in seq],summary=summary)
        b = ((arm, {}, {}), [])
        orig, old_launch, _ = api.view(ctx,owner,b,None)
        with patch.object(o,"load",return_value=(api,None)):
            alt,_ = c.load(ctx.scope)
        r, launch, reader = alt.view(ctx,owner,b,None)
        self.assertIs(reader.__globals__["expected"],launch)
        self.assertIs(alt.observe,api.observe)
        self.assertEqual(orig.keys,r.keys)
        root = ctx.scope/"Aobs"
        before, files = old_launch(orig,root,"Aobs",1)
        plan, tree = launch(r,root,"Aobs",1)
        self.assertEqual(tree,files)
        self.assertEqual(plan,dict(before,argv=[*before["argv"],c.OPTION,"892"],
            natural_replay={**before["natural_replay"], "blocks50":r.binding["blocks50"]},
            original_launcher_sha=before["launcher_sha"],launcher_sha=c.digest(c.__file__)))
        self.assertNotIn("blocks50",orig.binding)
        self.assertEqual(r.binding["blocks50"]["blocks"],892)
        with self.assertRaises(ValueError):
            launch(r,root,"Bobs",1)
