"""Offline S41 launch, inverse-render and gate tests. No cache auditor required."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import observe41 as o

EXT = b"\n# cache observation fixture\n"
PINS = dict(o.PARENT, **{"observe41.py": o.digest(o.__file__),
                        "cache41_probe.py": o.sha(EXT), "cache41.py": "a"*64})


class Rendering(unittest.TestCase):
    def test_inverse_rejects_resealed_extension(self):
        x = o.derive(EXT, PINS)
        path = o.parent.z.HERE/"tw_observe.py"
        src = x.render(path.read_bytes(), "a"*64)
        self.assertEqual(src, o.parent.render(path.read_bytes(), "a"*64)+EXT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"Bobs"
            (root/"site").mkdir(parents=True)
            for body in (src, src+b"\n", src.replace(b"_LIMIT27=48", b"_LIMIT27=47")):
                (root/"site/tw_observe.py").write_bytes(body)
                plan = root/"ENTRY_PLAN.json"
                plan.write_text(json.dumps(dict(plugin_hashes={"tw_observe.py":o.sha(body)})))
                arm = dict(summary=dict(owner=root.parent.name, plan_sha256=o.digest(plan)))
                with patch.object(o.state38.obs, "trace", side_effect=RuntimeError("opened")):
                    if body == src:
                        with self.assertRaisesRegex(RuntimeError, "opened"):
                            x.audit(root, arm)
                    else:
                        with self.assertRaisesRegex(ValueError, "observer"):
                            x.audit(root, arm)
        with self.assertRaisesRegex(ValueError, "probe"):
            o.derive(EXT+b"\n", PINS)

    def test_b_and_native_r_stage_with_pinned_observer(self):
        # Reuse the complete S38 CPU deployment fixture including its real mp.stage.
        import test_observe38 as fixture
        x = o.derive(EXT, PINS)
        staging = fixture.Staging
        staging.setUpClass()
        self.addCleanup(staging.doClassCleanups)
        case = staging()
        self.addCleanup(case.doCleanups)
        with patch.object(o.parent, "render", x.render):
            case.setUp()
        c = case.ctx
        keys = o.parent.z.OBS.fc.KEYS
        order = [0,1]+list(reversed(range(2,34)))
        seq = [o.parent.z.OBS.token_hash(c.prompts[i]) for i in order]
        summary = dict(plan_sha256="plan", layout_sha256="layout",
                       first_seen_worker=[keys[i] for i in order[2:]])
        arm = dict(layout=[[[s,0,1,0]] for s in seq], summary=summary)
        r, launcher, inspector = x.view(c, c.scope/"candidate", ((arm,{},{}),[]), None)
        self.assertEqual(r.keys, seq)
        self.assertIs(inspector.__globals__["expected"], launcher)
        for ctx, launch, role in ((c,x.expected,"Bobs"),(r,launcher,"Aobs")):
            root = c.scope/role
            root.mkdir()
            plan, tree = launch(ctx, root, role, 1)
            env, pins = ctx.mp.stage(ctx.h, root, plan["spec"])
            self.assertEqual(plan["plugin_hashes"], pins)
            self.assertEqual(plan["sources41"], PINS)
            self.assertEqual(plan["launcher_sha"], o.digest(o.__file__))
            self.assertEqual(pins["tw_observe.py"], c.rendered["tw_observe.py"])
            self.assertTrue((root/"site/tw_observe.py").read_bytes().endswith(EXT))
            if role == "Bobs":
                self.assertEqual(env["VLLM_PLUGINS"], "ascend,q38_observe,q38_weave")
                self.assertTrue(plan["free_admission"])
                self.assertEqual(plan["stack_verification"], c.prior)
            else:
                self.assertEqual(env["VLLM_PLUGINS"], "ascend,q38_observe,q38_wave")
                self.assertTrue(plan["ordered_api_only"])
                self.assertEqual(set(pins), {"tw_observe.py","tw_wave.py","tw_capture.py"})
                self.assertEqual((root/"site/tw_wave.py").read_bytes(),
                                 o.native.legacy.nat.render(seq))
            o.base.q64.check_site(root, tree)


class Entry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name).resolve()
        self.b, self.r = d/"candidate", d/"native"
        self.b.mkdir()
        self.r.mkdir()
        ctx = NS(scope=d, baseline="old", rendered={"tw_observe.py":"observer"}, prior={})
        direct = dict(direct_calls=192, verified_calls=0, steps=1,
                      unverified_shape_layer_count=0, fallback_per_rank={})
        self.arm = dict(summary=dict(vtc22=direct, uncovered_rows=[]))
        observed = ((self.arm,{},{}),[])
        replay = ((dict(summary={}),{},{}),[])
        self.api = NS(pins=PINS, setup=Mock(return_value=(ctx,"receipts")), expected=None,
                      observe=Mock(return_value=observed),
                      audit=Mock(return_value=dict(summary={"state":1})),
                      view=Mock(return_value=(NS(binding={}),None,Mock(return_value=replay))))
        self.cache = NS(audit=Mock(side_effect=lambda root,arm:
                        dict(summary={"role":root.name,"prior_depth_exact":True},
                             private="not-for-export")),
                        compare=Mock(return_value=dict(exact=True)))
        self.score = dict(ordered_exact=True, committed_exact=True)
        self.result = dict(gates={"focus_logits":True},
                           alignment=dict(http=dict(warm_exact=2,measured_exact=32)))
        for mod, func, value in ((o,"load",(self.api,self.cache)),
                                 (o.state38,"compare",self.score),
                                 (o.native,"compare",self.result)):
            m = patch.object(mod, func, return_value=value)
            m.start()
            self.addCleanup(m.stop)
        self.args = ["--work",str(d),"--proof",str(d/"proof.json"),"--pin","b"*64]
        self.rargs = ["audit","R",*self.args,"--candidate",str(self.b),"--owner",str(self.r)]

    def invoke(self, args, status=0):
        with patch("builtins.print") as saved:
            if status:
                with self.assertRaises(SystemExit) as exc:
                    o.cli(args)
                self.assertEqual(exc.exception.code, status)
            else:
                o.cli(args)
            raw = saved.call_args.args[0]
            self.assertNotIn("not-for-export", raw)
            return json.loads(raw)

    def test_b_has_no_control(self):
        args = ["audit","B",*self.args,"--owner",str(self.b)]
        result = self.invoke(args)
        self.assertFalse(result["free_pair"])
        self.assertNotIn("replay_exact", result)
        self.assertNotIn("control", result)
        self.assertEqual(result["cache_summary"]["role"], "Bobs")
        self.api.view.assert_not_called()
        self.cache.compare.assert_not_called()
        self.cache.audit.assert_called_once_with(self.b/"Bobs", self.arm)
        self.arm["summary"]["uncovered_rows"] = [5]
        for bad in (args,self.rargs):
            with self.assertRaisesRegex(ValueError, "unchecked"):
                o.cli(bad)

    def test_b_wrong_depth_prevents_replay(self):
        self.cache.audit.side_effect=lambda *args: dict(summary={"prior_depth_exact":False})
        with self.assertRaisesRegex(ValueError,"B prior depth drift"):
            o.cli(self.rargs)
        self.api.view.assert_not_called()

    def test_b_reopened_then_replay_all_gates(self):
        result = self.invoke(self.rargs)
        self.assertTrue(result["replay_exact"])
        self.assertFalse(result["full_state_credit"])
        self.assertIn("cache_summary_sha256", result["binding"])
        self.assertEqual([x.args[0] for x in self.cache.audit.call_args_list],
                         [self.b/"Bobs",self.r/"Aobs"])
        self.assertEqual([x["summary"]["role"] for x in self.cache.compare.call_args.args],
                         ["Aobs","Bobs"])
        for obj, key, wrong in ((self.score,"committed_exact",False),
                                (self.score,"ordered_exact",False),
                                (self.result["gates"],"focus_logits",False),
                                (self.cache.compare.return_value,"exact",False),
                                (self.cache.compare.return_value,"exact",1)):
            with self.subTest(key=key), patch.dict(obj, {key:wrong}):
                self.assertFalse(self.invoke(self.rargs,2)["replay_exact"])

    def test_role_ownership(self):
        for args in (["plan","R",*self.args], ["run","B",*self.args,"--candidate",str(self.b)],
                     ["audit","B",*self.args], ["plan","B",*self.args,"--owner",str(self.b)],
                     [*self.rargs[:-1],str(self.b)]):
            with self.assertRaises(ValueError):
                o.cli(args)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            o.cli(["audit","A",*self.args])


if __name__ == "__main__":
    unittest.main()
