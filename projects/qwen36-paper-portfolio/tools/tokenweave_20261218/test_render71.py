"""S71 CPU checks, including the unmodified S38 stage and inverse sampler reader."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import render71 as r
import test_observe38 as fixture


class Observer(unittest.TestCase):
    def setUp(self):
        self.src = r.parent.p.blob(r.parent.z.HERE/"tw_observe.py")
        self.focus = "a"*64

    def test_exact_append_and_clock_membership(self):
        body = r.render(self.src, self.focus)
        state = r.parent.render(self.src, self.focus)
        before = r.parent.z.render(self.src, self.focus)
        ext = r.clock.render(self.src, self.focus)[len(before):]
        self.assertEqual(body, state+ext)
        self.assertEqual(r.sha(ext), r.SUFFIX)
        self.assertEqual(body.count(b"def _snapshot38("), 1)
        self.assertEqual(body.count(b"def _register29("), 1)
        self.assertFalse(any(k in ext for k in (b".cpu(", b".synchronize(", b".item(")))
        ns = {}
        exec(body, ns)
        self.assertEqual(ns["_STEPS29"], r.STEPS)
        self.assertTrue(ns["_eligible29"]([[0,7182],[65536,2]]))
        self.assertFalse(ns["_eligible29"]([[0,7182],[32768,2]]))
        self.assertFalse(ns["_eligible29"]([[0,7181],[65536,2]]))
        with self.assertRaises(ValueError):
            r._extend(body,ext)
        with self.assertRaises(ValueError):
            r._extend(state,ext+b"\n")
        with patch.dict(r.PINS, {"cycle35.py": "0"*64}):
            with self.assertRaises(ValueError):
                r.suffix()

    def test_worker_hook_once_and_passthrough(self):
        ns = {}
        exec(r.render(self.src,self.focus), ns)
        values = []
        ns["_before29"] = lambda: None

        class Runner:
            input_batch = NS(req_ids=[1])
            def _model_forward(self, x):
                values.append(x)
                return x

        modules = {"torch": NS(npu=NS(is_current_stream_capturing=lambda:False)),
                   "vllm_ascend.worker.model_runner_v1": NS(NPUModelRunner=Runner)}
        with patch.dict(sys.modules, modules), patch.dict("os.environ", Q38_OBSERVE="fixture",
                     Q38_WEAVE_MODE="measure", Q38_OBSERVE_LENGTH="65536", HCCL_DETERMINISTIC="true"):
            ns["register"]()
            first = Runner._model_forward
            ns["register"]()
            self.assertIs(Runner._model_forward, first)
            self.assertTrue(first._overlap29)
            marker = object()
            self.assertIs(Runner()._model_forward(marker), marker)
            self.assertEqual(values, [marker])

    def test_inverse_requires_both_observers(self):
        state = r.parent.render(self.src,self.focus)
        source = r.render(self.src,self.focus)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"Bobs"
            (root/"site").mkdir(parents=True)
            plan = root/"ENTRY_PLAN.json"
            for body in (source, state, source+b"\n", source.replace(b"_LIMIT27=48",b"_LIMIT27=47"),
                         source.replace(b"136, 168",b"137, 168")):
                (root/"site/tw_observe.py").write_bytes(body)
                plan.write_text(json.dumps(dict(plugin_hashes={"tw_observe.py":r.sha(body)})))
                arm = dict(summary=dict(owner=root.parent.name, plan_sha256=r.digest(plan)))
                with patch.object(r.state38.obs,"trace",side_effect=RuntimeError("opened")):
                    if body == source:
                        with self.assertRaisesRegex(RuntimeError,"opened"):
                            r.audit(root,arm)
                    else:
                        with self.assertRaisesRegex(ValueError,"observer"):
                            r.audit(root,arm)
        with self.assertRaisesRegex(ValueError,"Bobs"):
            r.audit(Path("Aobs"), {})


class RealStaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Staging.setUpClass()
        cls.addClassCleanup(fixture.Staging.doClassCleanups)

    def setUp(self):
        case = fixture.Staging()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.ctx = case.ctx

    def test_only_observer_changes(self):
        c = self.ctx
        root = c.scope/"Bobs"
        root.mkdir()
        plan, _ = r.parent.expected(c,root,"Bobs",1)
        old = deepcopy(plan)
        attrs = (c.prior,c.h,c.prompts,c.inspector)
        self.assertIs(r.inject(c),c)
        self.assertEqual(attrs, (c.prior,c.h,c.prompts,c.inspector))
        after, tree = r.parent.expected(c,root,"Bobs",1)
        env,pins = c.mp.stage(c.h,root,after["spec"])
        self.assertEqual((env,pins),(after["plugin_env"],after["plugin_hashes"]))
        self.assertEqual({k for k in pins if pins[k] != old["plugin_hashes"][k]}, {"tw_observe.py"})
        old["plugin_hashes"] = pins
        self.assertEqual(after,old)
        self.assertEqual((root/"site/tw_observe.py").read_bytes(),
                         r.render(r.parent.p.blob(r.parent.z.HERE/"tw_observe.py"),c.prompt))
        r.parent.base.q64.check_site(root,tree)
        with self.assertRaises(ValueError):
            r.inject(c)
        with self.assertRaises(ValueError):
            r.parent.expected(c,c.scope/"Aobs","Aobs",1)

    def test_fail_before_mutation(self):
        c = self.ctx
        old = c.mp.stage
        for key,value in (("length",32768),("prompt","f"*64),("prior",None),
                          ("rendered",dict(c.rendered,**{"tw_live.py":"0"*64}))):
            with patch.object(c,key,value), self.assertRaises(ValueError):
                r.inject(c)
            self.assertIs(c.mp.stage,old)
        site = old.__globals__["HERE"]
        class Other:
            def __truediv__(self,key):
                return NS(read_bytes=lambda:(site/key).read_bytes()+b"\n")
        with patch.dict(old.__globals__,{"HERE":Other()}), self.assertRaises(ValueError):
            r.inject(c)
        self.assertIs(c.mp.stage,old)


if __name__ == "__main__":
    unittest.main()
