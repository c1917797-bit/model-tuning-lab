"""S60 CPU contracts. Synthetic S42 views and four-step cache samples only.

No MAIN lease, HTTP service, inference, real prompts or device access.
"""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import oracle38
import select37
import state60 as s
import test_cache41 as cache_fixture
import test_free42 as transport
import test_q32free27 as launch

HERE = Path(__file__).resolve().parent
A, B = "Aobs", "Bobs"


class Local(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.use = stack.enter_context
        self.addCleanup(stack.close)
        self.scope = Path(self.use(tempfile.TemporaryDirectory())).resolve()
        self.base = self.scope/"tools"
        src = self.base/"tw41-cache.7FXX4Eoi"
        src.mkdir(parents=True)
        for file in s.ORIGINAL:
            (src/file).write_bytes((HERE/file).read_bytes())
        self.folder = self.base/"state60"
        self.folder.mkdir()
        self.use(patch.object(s, "ROOT", self.folder))
        self.use(patch.object(s.v, "ROOT", self.folder))
        self.pins = s.materialize(self.base)
        reader = self.folder/"cache41.py"
        self.cache = s.v.p.module(reader, reader.read_bytes())
        self.use(patch.dict(sys.modules, {"cache41": self.cache}))


class Staging(Local):
    def test_isolated_q32_reader_and_immutable_probe(self):
        self.assertEqual(self.cache.LENGTH, 32768)
        self.assertEqual(s.materialize(self.base), self.pins)
        for name, pin in self.pins.items():
            src = self.base/"tw41-cache.7FXX4Eoi"/name
            self.assertEqual(s.digest(src), s.ORIGINAL[name])
            new = (self.folder/name).read_bytes()
            self.assertEqual(s.sha(new), pin)
            self.assertNotIn(b"65536", new)
        probe = self.folder/"cache41_probe.py"
        mod = s.v.p.module(probe, probe.read_bytes())
        self.assertEqual(mod._index41([["p", 16128, 7168], ["q", 32768, 2]],
                         [False, True], [[2, 3]], [1], [1]), [[[1], 0], [[2, 3], 1]])
        with self.assertRaises(ValueError):
            mod._index41([["p", 32767, 2]], [True], [[2, 3]], [], [1])
        probe.write_bytes(b"other")
        with self.assertRaises(ValueError):
            s.materialize(self.base)
        self.assertEqual(probe.read_bytes(), b"other")

    def test_real_q32_staging_and_prior_binding(self):
        # Use the S42 renderer and mp_run.stage. Only replace the private setup
        # and the S58 live file, rebuilt from its actual Q32 base and S38 loader.
        launch.Launch.setUp(self)
        self.use(patch.object(s.f, "HERE", self.folder))
        pack = select37.render("pack", (HERE/"pack33.py").read_bytes())
        source = (self.folder/"tw_live.py").read_bytes()
        live = s.private(oracle38.plugin, LIVE=s.v.p.OLDLIVE)(source, pack)
        self.assertEqual(s.sha(live), s.v.p.LIVE)
        contexts = {}
        for role in (A, B):
            ctx = launch.old.old.Replay.context(self, 32768)
            ctx.h.BASE = s.f.OBS.fc.BASE
            ctx.pins = {"timed_c32_client": s.f.pump.identity()["wire"]}
            ctx.prompts = [[i]*32768 for i in range(34)]
            ctx.sources42 = {}
            ctx.prior = {"verification_only": True, "owner": "original"} if role == B else None
            with patch.object(s.f.base, "setup", return_value=ctx):
                ctx = s.f.q.setup(self.d/"pressure02", role)
            x, _ = s.f.expected(ctx, Path("/plan")/role, role, 1)
            doc = dict(plugins=x["plugin_hashes"], env=x["plugin_env"], prior=ctx.prior,
                       ingress41=x["ingress41"])
            (s.f.HERE/(role+"-plan.json")).write_bytes(s.encoded(doc))
            contexts[role] = ctx
        b = contexts[B]
        b.parent_proof, b.prior = b.prior, {"owner": s.v.OWNER, "verification_only": True}
        b.rendered["tw_live.py"] = s.v.p.LIVE
        previous = b.mp.stage.__globals__["HERE"]

        class Site:
            def __truediv__(self, key):
                return NS(read_bytes=lambda: live) if key == "tw_live.py" else previous/key

        b.mp.stage = s.private(b.mp.stage, HERE=Site())
        with patch.object(s.f, "setup", return_value=contexts[A]), \
             patch.object(s.v, "setup", return_value=b):
            configured, plans = s.pair(self.base/"pressure02")
        for role in (A, B):
            plan = plans[role]
            s.f.pump.control(plan)
            self.assertEqual(plan["sources41"], self.pins)
            self.assertEqual(plan["plugin_env"]["Q38_OBSERVE_LENGTH"], "32768")
            self.assertEqual(plan["launcher_sha"], s.digest(s.__file__))
            self.assertNotIn("--num-gpu-blocks-override", plan["argv"])
            self.assertEqual("tw_live.py" in plan["plugin_hashes"], role == B)
            site = configured[role].mp.stage.__globals__["HERE"]
            body = (site/"tw_observe.py").read_bytes()
            self.assertEqual(s.sha(body), plan["plugin_hashes"]["tw_observe.py"])
            self.assertEqual(body, s.f.q.render(b.prompt)+b"\n"+(s.ROOT/"cache41_probe.py").read_bytes())
        self.assertEqual(plans[B]["stack_verification"], b.prior)
        with patch.dict(b.parent_proof, owner="other"), self.assertRaises(ValueError):
            s.plan(b, B)


class Evidence(Local):
    def setUp(self):
        super().setUp()
        self.ctx, self.owners, self.views = {}, {}, {}
        self.helpers = self.base/"pressure02"
        self.frames = deepcopy(cache_fixture.fixture())
        for frame in self.frames:
            for row in frame["rows"]:
                row[1] -= 32768
        self.use(patch.object(self.cache, "_sampler", return_value=(
            self.frames, list(range(10, 14)), "d"*64)))
        for number, role in enumerate((A, B), 1):
            owner = self.scope/(s.STAGES[role]+".A12bc3DE")
            (owner/role/"q38_cache41").mkdir(parents=True)
            self.owners[role] = owner
            (owner/"exit_code").write_bytes(b"0\n")
            (owner/"SHA256SUMS").write_bytes((s.digest(owner/"exit_code")+"  exit_code\n").encode())
            ctx = NS(scope=self.scope, env_sha="env", baseline="old", prompts=list(range(34)),
                     sources42=self.pins, prior=None if role == A else {"owner": s.v.OWNER})
            self.ctx[role] = ctx
            (s.ROOT/(role+".start")).write_bytes(s.f.start(ctx, role, owner))
            view = transport.fixture(number)
            view.arm["summary"]["owner"] = owner.name
            for i, row in enumerate(view.arm["rows"]):
                row["cached"] = 16128 if i else 0
            view.arm["steps"] = [(1, 8064, 0, 0)]*66 + [(1, 256, 1, 2)]
            self.views[role] = view
            for rank in range(4):
                self.emit(role, rank)
        self.use(patch.object(s.f, "observed", lambda ctx, owner, role: self.views[role]))
        self.use(patch.object(s.v, "receipt_functions", return_value=NS(
            receipts=lambda *args: (dict(pids=list(range(10, 14))), None, None, None))))
        self.weights = self.use(patch.object(s.v, "validate_weights", return_value=[
            dict(rank=i, exact_roundtrips=173) for i in range(4)]))
        self.old = NS(prompts=list(range(34)), env_sha="env")
        self.use(patch.object(s.v.old, "reopen", return_value=(
            None, None, None, self.views[A], self.views[B], self.old, None, None)))

    def emit(self, role, rank, change=None):
        root = self.owners[role]/role
        docs = cache_fixture.cache_records(cache_fixture.fixture(), root, rank, "d"*64)
        docs[0]["length"] = 32768
        self.assertEqual(len(docs)-1, len(self.frames))
        for line, frame in zip(docs[1:], self.frames):
            rows = [r[:3] for r in frame["rows"]]
            line["layout"] = s.sha(json.dumps(rows, separators=(",", ":")).encode())
        if change:
            change(docs)
        cache_fixture.emit(root/"q38_cache41"/f"rank-{rank}.jsonl", docs)

    def audit(self, role):
        report = s.audit(self.helpers, self.ctx, role, self.owners[role])
        if role == A:
            (s.ROOT/"Aobs.json").write_bytes(s.encoded(report))
            (s.ROOT/"Aobs.exit").write_text(str(report["diagnostic_exit"]))
        return report

    def test_both_arms_exact_and_reopen_no_credit(self):
        a = self.audit(A)
        self.assertEqual(a["diagnostic_exit"], 0)
        self.assertNotIn("comparison", a)
        b = self.audit(B)
        self.assertEqual(b["diagnostic_exit"], 0)
        self.assertEqual(b["comparison"]["matched_outputs"], 17408)
        self.assertTrue(b["cache_comparison"]["exact"])
        self.assertEqual(b["cache"]["hashes"], 4*4*128)
        self.assertEqual(b, self.audit(B))
        for report in (a, b):
            for k in ("formal", "timing_authorized", "numerical_gate_passed", "full_state_credit"):
                self.assertIs(report[k], False)

    def test_reject_warmup_and_measured_apc_or_work_drift(self):
        view = self.views[A]
        for i in (0, 1, 2, 33):
            with self.subTest(i=i), patch.dict(view.arm["rows"][i], cached=123), \
                 self.assertRaisesRegex(ValueError, "APC"):
                self.audit(A)
        view.arm["steps"].pop()
        with self.assertRaisesRegex(ValueError, "APC"):
            self.audit(A)

    def test_mark_single_cache_bit_at_first_affected_layer(self):
        self.audit(A)
        def flip(lines):
            value = lines[3]["states"][7]
            value[3] = f"{int(value[3], 16)^1:064x}"
        self.emit(B, 3, flip)
        doc = self.audit(B)
        self.assertEqual(doc["diagnostic_exit"], 2)
        self.assertEqual(doc["comparison"]["matched_outputs"], 17408)
        self.assertEqual(doc["cache_comparison"]["first_difference"],
                         dict(step=3, rank=3, field="v", layer=3))

    def test_bad_prior_depth_blocks_followup(self):
        self.emit(A, 2, lambda rows: rows[3]["sequence"][1].__setitem__(1, 1))
        a = self.audit(A)
        self.assertEqual(a["diagnostic_exit"], 2)
        self.assertFalse(a["cache"]["prior_depth_exact"])
        with self.assertRaisesRegex(ValueError, "A was not validated"):
            self.audit(B)

    def test_wrong_coverage_and_silent_sample_drift(self):
        self.audit(A)
        b = self.views[B]
        with patch.dict(b.info["coverage"], prior_complete=False):
            self.assertEqual(self.audit(B)["diagnostic_exit"], 2)
        for key in ("hidden", "logits", "top", "prefix", "draft"):
            with self.subTest(key=key), patch.dict(b.focus[494], {key: "synthetic_change"}):
                result = self.audit(B)
                self.assertEqual(result["diagnostic_exit"], 2)
                self.assertEqual(result["focus"][key], dict(count=1, first=495))
                self.assertNotIn("synthetic_change", json.dumps(result))
        b.focus.pop()
        with self.assertRaisesRegex(ValueError, "state coverage"):
            self.audit(B)

    def test_changed_control_and_stale_reference(self):
        self.audit(A)
        with patch.object(self.old, "env_sha", "drift"), self.assertRaisesRegex(ValueError, "environment"):
            self.audit(B)
        (s.ROOT/"Aobs.exit").write_text("2")
        with self.assertRaisesRegex(ValueError, "A was not validated"):
            self.audit(B)
        (s.ROOT/"Aobs.exit").write_text("0")
        (self.owners[A]/"Aobs"/"late").write_bytes(b"x")
        with self.assertRaises(ValueError):
            self.audit(B)

    def test_equal_output_but_arrival_or_layout_shift(self):
        self.audit(A)
        b = self.views[B]
        order = b.info["first_seen_worker"]
        order[0], order[1] = order[1], order[0]
        moved = self.audit(B)
        self.assertEqual(moved["diagnostic_exit"], 2)
        self.assertFalse(moved["comparison"]["gates"]["worker_order"])
        self.assertEqual(moved["comparison"]["matched_outputs"], 17408)
        order[0], order[1] = order[1], order[0]
        b.arm["layout"][50] = -1
        layout = self.audit(B)
        self.assertEqual(layout["diagnostic_exit"], 2)
        self.assertEqual(layout["comparison"]["first_layout_step_difference"], 51)

    def test_no_candidate_launch_after_failed_audit(self):
        self.helpers.mkdir()
        self.ctx[B].h = NS(owner_dir=lambda: self.owners[B])
        (s.ROOT/"plan.json").write_bytes(s.encoded({}))
        (s.ROOT/"Aobs.exit").write_text("0")
        (s.ROOT/"Aobs.json").write_bytes(s.encoded(dict(diagnostic_exit=2)))
        with patch.object(s, "pair", return_value=(self.ctx, {})), \
             patch.object(sys, "argv", ["state60.py", "run", str(self.helpers), B]), \
             patch.object(s.f.base, "run") as run:
            with self.assertRaisesRegex(ValueError, "A required"):
                s.main()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
