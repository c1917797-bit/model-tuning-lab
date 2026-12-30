"""Exercise host admission, the synchronous collector, settlement boundaries and replay."""

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import switch_ascend_context_cases as inputs
import switch_ascend_public_quality_cases as fx


class Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for case in (fx.Public, inputs.Context):
            case.setUpClass()
            cls.addClassCleanup(case.doClassCleanups)
        source = inputs.Context()
        cls.report = source.report(source.request(fx.Public.paths))

    def setUp(self):
        import switch_ascend_host as host

        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.plan, obs = fx.Public.plan, fx.Public.obs
        self.job = dict(
            plan=self.plan,
            performance=dict(observation=obs),
            progress_sha256=fx.digest("last section"),
        )
        self.initial = dict(task_sha256=fx.digest("task"))
        h = self.host = host.Runtime.__new__(host.Runtime)
        h.image = "one image"
        h.audit_root = self.root
        h.inputs = dict(review_sha256=fx.digest("review"))
        h.quality_timeout = 120
        h.sandbox = None
        h.quality_request = fx.public.prepare(
            fx.Public.paths,
            environment_sha256=fx.digest(h.image),
            template_sha256=fx.digest("shared template"),
        )
        self.parent = fx.digest(fx.public.freeze(self.plan, obs, h.quality_request))
        self.folder = self.root / "public" / self.parent
        self.provider = fx.fx.Fixture(obs)
        self.auth, self.logs = [], []

        @contextmanager
        def factory(*args):
            with self.provider.activate(*args) as (active, _):
                engine = fx.fx.Sync()
                yield active, engine, engine.sampling, engine, [2]

        h.open_quality = factory
        h.audit = lambda raw: self.logs.append(raw["dataset"]) or fx.digest(raw)
        h.authorize = lambda req: self.auth.append(deepcopy(req)) or fx.digest(req)
        h.billing = SimpleNamespace(
            root=self.root,
            grant=dict(expires_unix_ns=10**20, limit_ns=10**16),
            assert_released=lambda: dict(settled_card_ns=0),
        )
        self.price()

    def price(self, *, blocked=True, input_error=None):
        report = deepcopy(self.report)
        report.update(
            plan_sha256=fx.digest(self.plan),
            request_sha256=fx.digest({"spec": self.host.quality_request["spec"]}),
        )
        if blocked:
            report.update(status="capacity_exceeded", feasible=False)
            report["arms"]["old_best"]["datasets"]["longbenchv2"]["over_model_limit"] = 1
        if input_error == "local":
            row = report["arms"]["old_best"]["datasets"]["longbenchv2"]
            row.update(
                errors=["lossy_input"], reasons=["lossy_input", "context"], roundtrip_exact=False
            )
            report.update(
                status="unverifiable",
                feasible=False,
                reasons=["old_best.longbenchv2.lossy_input", "old_best.longbenchv2.context"],
            )
        if input_error == "global":
            report.update(
                status="unverifiable",
                feasible=False,
                arms={},
                pending={},
                reasons=["unsupported_chat_template"],
            )
        pin = fx.digest(report)
        self.preflight = self.root / (pin + ".json")
        self.preflight.write_text(json.dumps(report))
        self.host.quality_plans = {
            fx.digest(self.plan): dict(
                preflight_sha256=pin,
                **{
                    k: report[k]
                    for k in (
                        "status",
                        "pending",
                        "feasible",
                        "request_sha256",
                        "timeout_s",
                        "estimated_wall_ns",
                        "estimated_card_ns",
                    )
                },
            )
        }

    def dispatch(self, write=True):
        return self.host.public_quality(self.job, self.initial, self.root, write=write)

    def test_concurrent_hold_precedes_previous_result_or_new_admission(self):
        import switch_rewrite_concurrent as concurrent

        self.job["plan"] = deepcopy(self.plan)
        self.job["plan"]["preflight"]["profiles"]["new"]["concurrent_validation"] = dict(
            aliases={}, session_s=3, cleanup_s=1, timeout_s=2
        )
        self.job["service_evidence"] = True
        with patch.object(concurrent, "review", return_value=dict(session_s=3)):
            pending = concurrent.commitment(self.job["plan"])
            for write in (False, True):
                with self.assertRaisesRegex(ValueError, "need_concurrent"):
                    self.dispatch(write)
        self.assertFalse(self.auth or self.logs or self.folder.exists())

        # A caller replaying a previous fixed-only job cannot discard the register's hold.
        self.job["plan"] = self.plan
        self.price(blocked=False)
        self.dispatch()
        self.assertTrue((self.folder / "result.json").is_file())
        self.host.billing.state = dict(concurrent_commitment=pending)
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            self.dispatch(False)
        self.assertEqual(len(self.auth), 1)

    def test_service_bound_public_contract_and_queue_need_the_same_observation(self):
        # Isolate dispatch from the independent service verifier.
        original = self.job["performance"]["observation"]
        end = original["released_ns"] + 1
        summary = dict(
            status="passed",
            end_ns=end,
            task_sha256=original["task_sha256"],
            proofs=[fx.digest("child lease"), fx.digest("child release")],
        )
        self.job["concurrent"] = summary
        self.host.billing.state = dict(concurrent_commitment={"fixture": True})
        self.host.billing.require_concurrent = lambda plan, row: self.assertEqual(row, summary)
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            self.dispatch()
        obs = self.job["performance"]["observation"] = dict(
            original,
            fixed_released_ns=original["released_ns"],
            released_ns=end,
            concurrent_sha256=fx.digest(summary),
        )
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            self.dispatch()
        obs["proofs"] = sorted([*obs["proofs"], *summary["proofs"]])
        self.provider = fx.fx.Fixture(obs)
        report = self.dispatch()
        self.assertNotEqual(report["contract_sha256"], self.parent)
        self.assertEqual(self.auth[0]["concurrent_sha256"], fx.digest(summary))
        obs["released_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "need_concurrent"):
            self.dispatch(False)
        self.assertEqual(len(self.auth), 1)

    def test_capacity_block_runs_exactly_one_complete_suite_and_replays(self):
        preview = self.dispatch(False)
        self.assertEqual(preview["queue"]["next_dataset"], "gsm8k")
        self.assertEqual(preview["queue"]["pending"]["longbenchv2"], ["old_best.context"])
        self.assertFalse(self.auth or self.folder.exists())
        report = self.dispatch()
        self.assertEqual(report["attempted_dataset"], "gsm8k")
        self.assertEqual(self.logs, ["gsm8k"] * 9)
        self.assertEqual(len(self.provider.closed), 3)
        self.assertFalse(report["public_quality_pass"] or report["passed"] or report["datasets"])
        self.assertIsNone(report["queue"]["next_dataset"])
        part = report["independent_suites"]["gsm8k"]
        self.assertEqual(set(part["datasets"]), {"gsm8k"})
        self.assertEqual(self.auth[0]["contract_sha256"], part["contract_sha256"])
        self.assertEqual(self.auth[0]["parent_contract_sha256"], self.parent)
        self.assertEqual(self.auth[0]["estimated_card_ns"], preview["queue"]["estimated_card_ns"])
        self.assertEqual(self.dispatch()["independent_suites"]["gsm8k"], part)
        self.assertEqual(len(self.auth), 1)
        path = self.folder / "gsm8k" / "result.json"
        doc = json.loads(path.read_bytes())
        doc["record"]["quality"]["datasets"] = {}
        doc["sha256"] = fx.digest(doc["record"])
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "assessment drift"):
            self.dispatch()

    def test_indivisible_pin_and_no_capacity(self):
        self.host.quality_request["contract_sha256"] = self.parent
        self.assertNotIn("queue", self.dispatch())
        del self.host.quality_request["contract_sha256"]
        self.host.billing.grant["limit_ns"] = 0
        self.assertIsNone(self.dispatch()["queue"]["next_dataset"])
        self.assertFalse(self.auth or self.logs)

    def test_reprice_continues_remaining_suite_without_combining_scores(self):
        self.dispatch()
        self.price(blocked=False)
        self.assertEqual(self.dispatch(False)["queue"]["next_dataset"], "longbenchv2")
        report = self.dispatch()
        self.assertEqual(set(report["independent_suites"]), {"gsm8k", "longbenchv2"})
        self.assertFalse(report["public_quality_pass"] or report["passed"])
        self.assertIsNone(self.dispatch()["queue"]["next_dataset"])
        self.assertEqual(self.logs, ["gsm8k"] * 9 + ["longbenchv2"] * 9)
        self.assertEqual(len(self.auth), 2)

    def test_complete_plan_uses_one_contract(self):
        self.price(blocked=False)
        result = self.dispatch()
        self.assertEqual(self.auth[0]["contract_sha256"], self.parent)
        self.assertNotIn("independent_suites", result)
        self.assertEqual(len(self.logs), 18)
        self.assertEqual(self.dispatch(), result)
        self.assertEqual(len(self.auth), 1)

    def test_insufficient_credit_after_authorization_and_preflight_drift(self):
        def drain(req):
            self.host.billing.grant["limit_ns"] = 0
            return fx.digest(req)

        self.host.authorize = drain
        with self.assertRaisesRegex(ValueError, "expired public quality budget"):
            self.dispatch()
        self.assertFalse(self.logs or (self.folder / "gsm8k" / "started").exists())
        self.preflight.write_text("{}")
        with self.assertRaisesRegex(ValueError, "queue preflight"):
            self.dispatch()

    def test_interruption_never_restarts(self):
        path = self.folder / "gsm8k" / "started"
        path.parent.mkdir(parents=True)
        path.write_text("unknown")
        with self.assertRaisesRegex(ValueError, "interrupted"):
            self.dispatch()
        self.assertFalse(self.auth or self.logs)

    def test_lossy_long_suite_cannot_hide_or_contaminate_other_inputs(self):
        self.price(input_error="global")
        self.assertNotIn("queue", self.dispatch())
        self.assertFalse(self.auth or self.logs)
        self.price(input_error="local")
        panel = self.dispatch()
        self.assertEqual(self.logs, ["gsm8k"] * 9)
        self.assertIn("old_best.lossy_input", panel["queue"]["pending"]["longbenchv2"])
        self.assertEqual(set(panel["independent_suites"]), {"gsm8k"})
        self.assertFalse(panel["public_quality_pass"])

    def test_missing_suite_directory_with_scheduler_seal_blocks_full_restart(self):
        self.price(blocked=False)
        seal = self.root / ("quality-" + fx.digest([self.parent, "gsm8k"]) + ".sha256")
        seal.write_text(fx.digest("previous result"))
        with self.assertRaisesRegex(ValueError, "interrupted"):
            self.dispatch()
        self.assertFalse(self.auth or self.logs)

    def test_regression_replayed_without_advancing_the_remaining_queue(self):
        import switch_ascend_quality_dispatch as dispatch

        collect = fx.public.collect

        def regression(*args, **kwargs):
            captured = collect(*args, **kwargs)
            captured["quality"].update(veto=True, public_status="regression")
            return captured

        with patch.object(fx.public, "collect", side_effect=regression):
            first = dispatch.dispatch(self.host, self.job, self.initial, self.root, write=True)
        self.assertTrue(first["veto"])
        self.price(blocked=False)
        preview = self.dispatch(False)
        self.assertTrue(preview["veto"])
        self.assertNotIn("queue", preview)
        self.assertEqual(len(self.auth), 1)

    def test_denial_applies_to_the_child_and_does_not_consume_history(self):
        with patch.object(self.host, "authorize", return_value="denied"):
            with self.assertRaisesRegex(ValueError, "public evaluation denied"):
                self.dispatch()
        self.assertFalse(self.logs or (self.folder / "gsm8k" / "started").exists())
        self.assertEqual(self.dispatch(False)["queue"]["next_dataset"], "gsm8k")
