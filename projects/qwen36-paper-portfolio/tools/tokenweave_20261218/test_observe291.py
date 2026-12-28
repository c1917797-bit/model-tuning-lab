"""CPU-only verifier tests. No model, installer, external service or hardware."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import observe291 as probe
import test_first22_probe as original
import test_observe


class Installation(unittest.TestCase):
    def test_package(self):
        site = probe.files()
        self.assertEqual(probe.add_plan()["plugin_hashes"],
                         {k: sha256(v).hexdigest() for k, v in site.items()})
        self.assertIn(b"q38_observe = q38_observe291:register",
                      site["q38_observe-0.1.dist-info/entry_points.txt"])
        self.assertTrue(site["tw_observe.py"].endswith((probe.HERE/"cache41_probe.py").read_bytes()))
        self.assertNotIn(b"_PROMPT26", site["tw_observe.py"])
        self.assertFalse(any("q38_weave" in name for name in site))
        with self.assertRaises(ValueError):
            probe._render((probe.HERE/"tw_observe.py").read_bytes()+b" ")

    def test_init_with_both_plugin_orders(self):
        for candidate, outer in ((False, False), (True, True), (True, False)):
            with self.subTest(candidate=candidate, outer=outer):
                self._initialize(candidate, outer)

    def _initialize(self, candidate, outer):
        class Worker:
            def init_device(self):
                return "ready"

        class Runner:
            def _model_forward(self):
                return 1

            def sample_tokens(self):
                return 2

            def _sample(self):
                return 3

        class Graph:
            def replay(self):
                return 4

        def weave():
            native = Worker.init_device

            def install(worker):
                Runner._model_forward._woven = True
                return native(worker)

            Worker.init_device = install

        site = probe.files()
        fake = {}
        for name in ("q38_observe291", "tw_observe", "tw_capture", "vllm_ascend",
                     "vllm_ascend.worker", "vllm_ascend.worker.worker", "torch",
                     "vllm_ascend.worker.model_runner_v1", "vllm_ascend.compilation",
                     "vllm_ascend.compilation.acl_graph", "vllm", "vllm.forward_context"):
            fake[name] = ModuleType(name)
        fake["vllm_ascend.worker.worker"].NPUWorker = Worker
        fake["vllm_ascend.worker.model_runner_v1"].NPUModelRunner = Runner
        fake["vllm_ascend.worker.model_runner_v1"].__file__ = "mock_runner.py"
        fake["vllm_ascend.compilation.acl_graph"].UpdatableGraph = Graph
        fake["vllm.forward_context"].get_forward_context = lambda: None
        for name in ("tw_capture", "tw_observe", "q38_observe291"):
            fake[name].__file__ = str(Path.cwd()/"mocksite"/(name+".py"))
            exec(site[name+".py"], vars(fake[name]))
        settings = dict(probe.env(Path.cwd()), HCCL_DETERMINISTIC="true",
                        Q38_WEAVE_DIR="private" if candidate else "")
        with patch.dict(sys.modules, fake), patch.dict(os.environ, settings):
            with patch.object(fake["tw_capture"], "sha", return_value=probe.first.RUNNER):
                if candidate and not outer:
                    weave()
                fake["q38_observe291"].register()
                fake["q38_observe291"].register()
                if candidate and outer:
                    weave()
                self.assertEqual(Worker().init_device(), "ready")
                self.assertTrue(Runner._model_forward._cache41)
                self.assertTrue(Runner.sample_tokens._first22)
                self.assertTrue(Runner._sample._tw_observed)
                self.assertEqual(bool(getattr(Runner._model_forward, "_woven", False)), candidate)


class Pair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the real event binder, first-emission cross-check and S38
        # committed/unused row auditor on 34*512 tokens, including clipped bonuses.
        original.Audit.setUpClass()
        arm = original.Audit.arm
        records = probe.first._bind(arm, original.Audit.items)
        frames, cases, geometry = test_observe.fixture(probe.LENGTH)
        _, _, _, meta = probe.obs.bind(frames, cases, probe.LENGTH, geometry)
        prefix = [probe.obs.token_hash([7]*i) for i in range(512)]
        for i, (frame, rows) in enumerate(zip(frames, arm["layout"], strict=True), 1):
            points, flat = [], 0
            for slot, (_, start, q, n) in enumerate(rows):
                pos = max(0, start+1-probe.LENGTH)
                scores = [[flat+j, "a"*64, "b"*64, True] for j in range(1+n)]
                points.append(None if start+q < probe.LENGTH else
                              [prefix[pos], frame["results"][slot][4], scores])
                flat += 1+n
            block = dict(width=12345, dtype="torch.float32", points=points) if any(points) else None
            frame.update(rows=rows, step=i, state38=block, trace27=None)

        def fixture(role):
            owner = "owner-"+role
            transport = dict(meta, owner=owner, sse_set_sha256=role)
            bound = dict(arm, release=role, pid=role, summary=transport)
            initial = dict(owner=owner, role=role, records=records, trace_sha256=role, sse_set_sha256=role)
            sample = probe.state._scores(frames, records, bound, "common")
            writes = dict(owner=owner, candidate=role == "Bobs", source="common", ranks=4,
                          layers=64, steps=len(frames), hashes=512*len(frames), totals_over_ranks={},
                          prior_depth_exact=True, first_depth_mismatches=[])
            point = probe.cache.Point("shared", "FULL", (1,), bytes(128*32))
            target = dict(summary=writes, ranks=[[point]*len(frames) for _ in range(4)])
            summary = dict(role=role, sample=sample["summary"], cache=writes,
                           first_emissions=34, transport=transport)
            return dict(first=initial, sample=sample, cache=target, summary=summary)

        cls.a, cls.b = fixture("Aobs"), fixture("Bobs")

    def test_coverage_and_no_raw_hashes(self):
        result = probe.compare(self.a, self.b)
        self.assertTrue(result["exact"])
        self.assertFalse(result["free_schedule"] or result["formal"] or result["draft_model_state"])
        self.assertEqual(result["sample"]["comparable_committed"], 17408)
        self.assertIsNone(result["first_difference"])
        self.assertNotIn("a"*64, json.dumps(result, allow_nan=False))
        with self.assertRaises(ValueError):
            probe.compare(self.a, self.a)

    def test_one_scalar_at_token_506(self):
        sample = self.b["sample"]
        rows = sample["committed"]["request-28"].copy()
        rows[505] = ("c"*64, rows[505][1])
        diff = dict(sample, committed={**sample["committed"], "request-28": rows})
        result = probe.compare(self.a, dict(self.b, sample=diff))
        self.assertFalse(result["exact"])
        self.assertEqual(result["first_difference"]["position"], 506)
        self.assertEqual(result["first_difference"]["fields"], ["hidden"])

    def test_cache_difference_and_missing_rows(self):
        ranks = [r.copy() for r in self.b["cache"]["ranks"]]
        ranks[3][44] = ranks[3][44]._replace(states=bytes(4095)+b"1")
        broken = dict(self.b, cache=dict(self.b["cache"], ranks=ranks))
        result = probe.compare(self.a, broken)
        self.assertFalse(result["exact"])
        self.assertEqual(result["first_difference"],
                         dict(scope="target", step=45, rank=3, field="v", layer=63))
        ranks[0].pop()
        with self.assertRaises(ValueError):
            probe.compare(self.a, broken)

    def test_shared_bad_depth_is_still_failure(self):
        with patch.dict(self.b["cache"]["summary"],
                        prior_depth_exact=False, first_depth_mismatches=[dict(step=8, rank=1)]):
            result = probe.compare(self.a, self.b)
            self.assertFalse(result["exact"])
            self.assertEqual(result["first_difference"]["scope"], "prior_depth")


if __name__ == "__main__":
    unittest.main()
