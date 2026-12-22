"""CPU-only S46 tests. Never launch a model or manufacture a service result."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import capacity46 as c
import test_observe41 as old

o = c.s41


def logs(root, n=c.TARGET, native=True):
    root.mkdir(exist_ok=True)
    (root/"server.stdout").write_text(f"NPU KV cache size: {n:,} tokens\n")
    line = f"native-capacity-control {c.RESERVE}\n" if native else ""
    (root/"server.stderr").write_text(line * 4)


class Launch(unittest.TestCase):
    def test_isolated_native_stage_and_inverse(self):
        import test_observe38 as fixture
        api = o.derive(old.EXT, old.PINS)
        fixture.Staging.setUpClass()
        self.addCleanup(fixture.Staging.doClassCleanups)
        case = fixture.Staging()
        self.addCleanup(case.doCleanups)
        with patch.object(o.parent, "render", api.render):
            case.setUp()
        ctx = case.ctx
        owner = ctx.scope/c.B_OWNER
        owner.mkdir()
        logs(owner/"Bobs", native=False)
        keys = o.parent.z.OBS.fc.KEYS
        order = [0, 1] + list(reversed(range(2, 34)))
        seq = [o.parent.z.OBS.token_hash(ctx.prompts[i]) for i in order]
        summary = dict(plan_sha256="plan", layout_sha256="layout",
                       first_seen_worker=[keys[i] for i in order[2:]])
        arm = dict(layout=[[[s, 0, 1, 0]] for s in seq], summary=summary)
        b = ((arm, {}, {}), [])
        orig, old_launch, _ = api.view(ctx, owner, b, None)
        with patch.object(o, "load", return_value=(api, None)):
            alt, _ = c.load(ctx.scope)
        r, launch, reader = alt.view(ctx, owner, b, None)
        self.assertIs(reader.__globals__["expected"], launch)
        self.assertEqual(orig.keys, r.keys)
        self.assertIs(alt.observe, api.observe)
        self.assertIs(alt.audit, api.audit)
        self.assertNotIn("capacity46", orig.binding)
        self.assertEqual(r.binding["capacity46"]["candidate"]["tokens"], c.TARGET)
        root = ctx.scope/"Aobs"
        root.mkdir()
        before, _ = old_launch(orig, root, "Aobs", 1)
        plan, tree = launch(r, root, "Aobs", 1)
        env, pins = r.mp.stage(r.h, root, plan["spec"])
        self.assertEqual(plan["plugin_env"], env)
        self.assertEqual(plan["plugin_hashes"], pins)
        self.assertEqual(plan["sources41"], before["sources41"])
        self.assertEqual(plan["launcher_sha"], c.digest(c.__file__))
        self.assertEqual(plan["original_launcher_sha"], before["launcher_sha"])
        self.assertEqual(plan["argv"], before["argv"])
        self.assertTrue(plan["ordered_api_only"])
        self.assertTrue(plan["simultaneous"])
        self.assertFalse(plan["free_admission"])
        self.assertEqual(env["VLLM_PLUGINS"], "ascend,q38_observe,q38_wave,q38_capacity")
        self.assertEqual(plan["spec"]["plugins"][:-1], before["spec"]["plugins"])
        self.assertEqual(pins, {**before["plugin_hashes"], c.MODULE: c.CONTROL})
        self.assertEqual((root/"site/tw_wave.py").read_bytes(), o.native.legacy.nat.render(seq))
        self.assertTrue((root/"site/tw_observe.py").read_bytes().endswith(old.EXT))
        self.assertNotIn(b"tw_capacity", (root/"site/tw_observe.py").read_bytes())
        self.assertEqual((root/"site/tw_capacity.py").read_bytes(), c.control().read_bytes())
        o.base.q64.check_site(root, tree)
        bplan, _ = alt.expected(ctx, owner/"Bobs", "Bobs", 1)
        self.assertNotIn("tw_capacity.py", bplan["plugin_hashes"])
        self.assertEqual(bplan["plugin_env"]["VLLM_PLUGINS"], "ascend,q38_observe,q38_weave")
        with self.assertRaises(ValueError):
            launch(r, root, "Bobs", 1)
        with patch.object(c, "CONTROL", "0"*64), self.assertRaises(ValueError):
            launch(r, root, "Aobs", 1)
        logs(owner/"Bobs", 735281, False)
        with self.assertRaisesRegex(ValueError, "cache size"):
            alt.view(ctx, owner, b, None)

    def test_missing_or_conflicting_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"Aobs"
            logs(root)
            rec = c.evidence(root)
            self.assertEqual(rec["tokens"], c.TARGET)
            self.assertEqual(rec["profile_markers"], [495452160]*4)
            for s in ("", "native-capacity-control 42",
                      f"native-capacity-control {c.RESERVE}\nNPU KV cache size: 735281 tokens",
                      f"native-capacity-control {c.RESERVE}\nweave-stream-workspace 123"):
                (root/"server.stderr").write_text(s)
                with self.assertRaises(ValueError):
                    c.evidence(root)
            logs(root, native=False)
            with self.assertRaises(ValueError):
                c.evidence(root)
            logs(root.parent/"Bobs")
            with self.assertRaises(ValueError):
                c.evidence(root.parent/"Bobs")


class Entry(unittest.TestCase):
    def setUp(self):
        old.Entry.setUp(self)
        self.b = self.b.parent/c.B_OWNER
        self.b.mkdir()
        self.rargs[-3] = str(self.b)
        logs(self.b/"Bobs", native=False)
        logs(self.r/"Aobs")
        _, _, reader = self.api.view.return_value
        def stage():
            pass
        def inspect(ctx, owner):
            return reader(ctx, owner)
        ordered = NS(binding={"source": c.B_OWNER}, mp=NS(stage=o.private(stage, HERE=None)))
        self.api.view.return_value = (ordered, None, inspect)

    def invoke(self, expected):
        with patch("builtins.print") as saved:
            if expected:
                with self.assertRaises(SystemExit) as exc:
                    c.cli(self.rargs)
                self.assertEqual(exc.exception.code, expected)
            else:
                c.cli(self.rargs)
        return json.loads(saved.call_args.args[0])

    def test_gate_and_scope(self):
        result = self.invoke(0)
        self.assertTrue(result["capacity_match"])
        self.assertTrue(result["replay_exact"])
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["formal"] or result["formal_performance"] or result["throughput_claim"])
        self.assertEqual(result["native_capacity"]["tokens"], 709817)
        self.assertEqual(result["binding"]["capacity46"]["candidate"]["tokens"], 709817)
        logs(self.r/"Aobs", 735281)
        result = self.invoke(2)
        self.assertFalse(result["capacity_match"] or result["replay_exact"])
        logs(self.r/"Aobs")
        for obj, key in ((self.score, "committed_exact"), (self.score, "ordered_exact"),
                         (self.result["gates"], "focus_logits"), (self.cache.compare.return_value, "exact")):
            with patch.dict(obj, {key: False}):
                result = self.invoke(2)
                self.assertFalse(result["replay_exact"])
                self.assertTrue(result["capacity_match"])

    def test_wrong_owner_and_no_b_rerun(self):
        for args in (["run", "B", *self.args],
                     ["plan", "R", *self.args, "--candidate", str(self.r)],
                     ["plan", "R", *self.args]):
            with self.assertRaisesRegex(ValueError, "sealed S41"):
                c.cli(args)
        self.api.setup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
