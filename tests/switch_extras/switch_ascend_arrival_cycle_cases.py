"""Priced target handoff to timed screening and replay, using CPU doubles only."""

from contextlib import contextmanager
from copy import deepcopy
import json
import time
from unittest.mock import patch

import switch_ascend_onboard_cases as onboard
import switch_ascend_screen_cases as streaming
import switch_profile_cycle_cases as fx

evidence = fx.cycle.joint.evidence


class TimedSwitch(fx.FundedFixture):
    def setUp(self):
        original = onboard.Onboard.run_pair

        def offered(owner, **opts):
            owner.policy["traffic"] = [
                dict(
                    workload_sha256=fx.digest(w),
                    concurrency=w["batch"],
                    cache_hit_rate=0,
                    arrivals_ms=[10 * j for j in range(w["batch"])],
                )
                for w in owner.policy["workloads"]
            ]
            return original(owner, **opts)

        # Enter before draft, source comparison, calibration and target review.
        with patch.object(onboard.Onboard, "run_pair", offered):
            super().setUp()

    @contextmanager
    def screen(self, arm, cfg, sid):
        prompts = [
            [json.dumps([i, r["id"]], separators=(",", ":")) for r in group]
            for i, group in enumerate(self.refs)
        ]
        widths = [w["input_tokens"] for w in self.case["workloads"]]

        class Engine(streaming.Engine):
            def encode(self, text, *, add_special_tokens):
                i, j = json.loads(text)
                return [0, i, j] + [1] * (widths[i] - 3)

        with super().screen(arm, cfg, sid) as proof:
            driver = streaming.screen.Screen(
                Engine(),
                case=self.case,
                references=self.refs,
                prompts=prompts,
                sample_id=sid,
                admitted=lambda req, actual: len(driver.routes) % cfg["dp"],
            )
            with driver:
                self.driver = driver
                yield proof
            streaming.screen.archive_cache(fx.digest, arm, proof, driver)

    def stream(self, i, key, sid, deadline, stop):
        # A miss then a pass exercise both reprofile gates. Delay the CPU
        # callback itself so the arrival clock and paid lease stay independent.
        slow_arm = (
            self.activations[sid] != "control"
            if len(self.profiles) == 1
            else self.activations[sid] == "control"
        )
        for event in self.driver.stream(i, key, sid, deadline, stop):
            if slow_arm and "token_id" in event:
                time.sleep(0.04)
            yield event

    def invoke(self, **kwargs):
        with patch.object(evidence, "_batch", side_effect=AssertionError):
            return fx.cycle.run(
                self.root,
                inputs=self.inputs,
                runtime=self,
                references=self.refs,
                study="trial",
                allocation=self.allocation,
                policy=dict(output_mode="natural"),
                diagnostic_only=True,
                max_sections=0,
                **kwargs,
            )

    def check_step(self, index, call, step):
        case, policy, request = call.args[:3]
        folder = self.root / "studies" / "trial" / f"trial-{index:04d}"
        self.assertEqual(fx.cycle.joint.load(folder / "request.json"), request)
        receipt = fx.cycle.joint.load(folder / "paired.json")
        self.assertEqual(step["receipt_sha256"], fx.digest(receipt))
        self.assertEqual(receipt["protocol"], "joint-arrivals/v1")
        (cell,) = receipt["cells"]
        self.assertEqual(len(cell["pairs"]), 4)
        for pair in cell["pairs"]:
            for arm in pair:
                self.assertEqual(len(arm["screen_cache"]["slots"]), 30)
                self.assertEqual(
                    [[r["arrival_ms"] for r in rows] for rows in arm["requests"]],
                    [w["arrivals_ms"] for w in self.case["traffic"]],
                )
        history = fx.cycle.joint.load(folder / "decision.json")
        row, decision = history["observations"][-1], history["decision"]
        self.assertEqual(row["screening_pass"], index == 1)
        self.assertEqual(row["hard_failures"], [])
        self.assertEqual(len(row["arrival_tail"]["pooled"]), 4)
        self.assertEqual(len(row["wall"]["control"]), 3)
        usage = row["screen_usage"]
        self.assertEqual(
            usage["quoted_ns"], evidence.traffic.quote_ns(case, request["treatment"], 3)
        )
        for measured in usage["by_arm"].values():
            self.assertEqual(measured["activations"], 4)
            self.assertGreaterEqual(measured["warmup_floor_ns"], 150_000_000 * measured["cards"])
        charges = decision["screen_budget"]["settlement"]["charged_ns"]
        self.assertEqual(len(charges), index + 1)
        self.assertGreaterEqual(charges[-1], usage["charged_ns"])
        self.assertEqual(row["request_sha256"], fx.digest(request))
        self.assertEqual(decision["profile_update"], row["profile_update"])
        if not index:
            self.assertEqual(
                decision["request"]["profile_update_sha256"], fx.digest(row["profile_update"])
            )
            self.assertEqual(decision["request"]["previous"][0]["content"], row["content_sha256"])
            self.check_downgrade(case, policy, request, receipt)
        return decision

    def check_downgrade(self, case, policy, request, receipt):
        stripped = deepcopy(receipt)
        (cell,) = stripped["cells"]
        for pair in cell["pairs"]:
            for arm in pair:
                del arm["arrival_order_sha256"]
        with self.assertRaisesRegex(ValueError, "unbound or reordered arrival sample"):
            evidence.verify(case, policy, request, stripped, set())
        # A fresh order digest alone cannot replace the independent route proof.
        for j, pair in enumerate(cell["pairs"]):
            for arm in pair:
                del arm["screen_cache"]
                arm["arrival_order_sha256"] = evidence.tail.order_pin(
                    arm, fx.digest(request), cell["workload_sha256"], j, stripped["protocol"]
                )
        with self.assertRaisesRegex(ValueError, "missing screening cache evidence"):
            evidence.verify(case, policy, request, stripped, set())

    def test_paid_arrivals_update_next_treatment_and_replay_once(self):
        self.assertEqual(len(self.book["quotes"]), 2)
        for entry in self.book["entries"]:
            pre = entry["plan"]["preflight"]
            self.assertEqual(pre["profiles"]["new"]["traffic"], self.case["traffic"])
            for report in pre["capacity"].values():
                self.assertEqual(report["requests"], 357)
                self.assertEqual([x["batch"] for x in report["batches"]], [1, 5, 8, 16])
        with patch.object(evidence, "collect", wraps=evidence.collect) as capture:
            first = self.invoke(max_trials=1)
            self.assertEqual(first["action"], "paused")
            self.assertEqual(self.meter.assert_released()["settlements"], 3)
            decision = self.check_step(0, capture.call_args, first["steps"][0])
            self.assertEqual(first["next_request"], decision["request"])
            self._restart()
            done = self.invoke(max_trials=1, expected_sha256=first["screen_sha256"])
            self.assertEqual(capture.call_count, 2)
            self.check_step(1, capture.call_args, done["steps"][1])
        self.assertEqual(len(done["steps"]), 2)
        self.assertEqual(
            (done["action"], done["screen_result"]), ("diagnostic_only", "screening_pass")
        )
        self.assertEqual(done["steps"][1]["candidate"], first["next_request"]["candidate"])
        self.assertEqual([session.cfg["dp"] for session in self.profiles], [1, 2, 1])
        self.assertEqual(len(self.activations), 16)
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile", "screen_and_reprofile"])
        paid = self.meter.assert_released()
        self.assertEqual(paid["settlements"], 5)
        self._restart()
        with (
            patch.object(self, "authorize", side_effect=AssertionError),
            patch.object(self, "open_profile", side_effect=AssertionError),
            patch.object(self, "activate", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "different cycle head"):
                self.invoke(max_trials=1, expected_sha256=first["screen_sha256"])
            replay = self.invoke(max_trials=0, expected_sha256=done["screen_sha256"])
        self.assertEqual(replay, done)
        self.assertEqual(self.meter.assert_released(), paid)
