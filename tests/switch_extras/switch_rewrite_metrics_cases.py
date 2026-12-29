"""In-memory arithmetic fixtures. Never load a rewrite corpus or start an engine."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_rewrite_metrics as metrics
    from switch_trial import digest
finally:
    sys.path.pop(0)


def sample_plan(scope="fixture", *, primary=80, extra=1):
    file_sha = digest("local-fixture")
    keys = [digest([file_sha, i + 1]) for i in range(primary + extra)]
    plan = dict(
        scope=scope,
        workload="query_rewrite",
        warmups=1,
        repeats=3,
        max_tokens=8,
        arms={
            name: dict(
                model_sha256=digest(["model", name[:3]]),
                tokenizer_sha256=digest(["tokenizer", name[:3]]),
                runtime_sha256=digest(["runtime", name]),
                hardware_sha256=digest("test-hardware"),
                devices=1,
            )
            for name in ("new_native", "new_optimized", "old_best")
        },
        prompts={key: digest(["test-input", i]) for i, key in enumerate(keys)},
        batches=[],
        coverage=[],
    )
    for n in (1, 5, 8, 16):
        plan["batches"].append(
            dict(batch=n, groups=[keys[j : j + n] for j in range(0, primary, n)])
        )
        padding = -extra % n
        tail = keys[primary:] + keys[:padding]
        plan["coverage"].append(
            dict(batch=n, groups=[tail[j : j + n] for j in range(0, len(tail), n)], padding=padding)
        )
    return plan


def receipt_for(plan, *, control="new_native", prior=None, section="batches"):
    """Illustrative pairs only. All times, peaks and identities are synthetic."""
    assert plan["scope"] in ("fixture", "cpu_diagnostic")
    candidate = "new_optimized"
    rec = dict(
        schema="switch-rewrite-receipt/v1",
        plan_sha256=digest(plan),
        scope=plan["scope"],
        section=section,
        control=control,
        candidate=candidate,
        prior_sha256=digest(prior) if prior is not None else None,
        batches=[],
    )
    clock = 1_000_000_000_000_000 if prior is not None else 1000
    if section == "coverage":
        clock += 500_000_000_000_000
    for spec in plan[section]:
        n = spec["batch"]
        rounds = []
        for j in range(plan["warmups"] + plan["repeats"]):
            pair = []
            for name in (control, candidate) if j % 2 == 0 else (candidate, control):
                unit = 1_000_000 if name == candidate else 2_000_000
                groups = []
                model = plan["arms"][name]
                pin = [rec["plan_sha256"], control, section, n, j, name]
                for keys in spec["groups"]:
                    rows = []
                    for i, key in enumerate(keys):
                        count = min(3, plan["max_tokens"])
                        rows.append(
                            dict(
                                request_sha256=key,
                                prompt_sha256=plan["prompts"][key],
                                input_tokens=32,
                                answer_sha256=digest([1, 2, 3][:count]),
                                tokens=count,
                                first_ns=clock + 2 * unit,
                                last_ns=clock + (count + 1) * unit,
                                end_ns=clock + (count + 2 + i) * unit,
                                finish="stop",
                                empty=False,
                            )
                        )
                    groups.append(dict(start_ns=clock, requests=rows))
                    clock = rows[-1]["end_ns"]
                pair.append(
                    dict(
                        name=name,
                        arm_sha256=digest(model),
                        sample_sha256=digest(["sample", pin]),
                        activation_sha256=digest(["proof", pin]),
                        quiescent=True,
                        released=True,
                        peak_bytes=None
                        if plan["scope"] == "cpu_diagnostic"
                        else [4096] * model["devices"],
                        groups=groups,
                    )
                )
            rounds.append(pair)
        rec["batches"].append(dict(batch=n, rounds=rounds))
    return rec


def _arms(receipt, name=None):
    for batch in receipt["batches"]:
        for pair in batch["rounds"]:
            for arm in pair:
                if name is None or arm["name"] == name:
                    yield arm


def _requests(arm):
    for group in arm["groups"]:
        yield from group["requests"]


class RewriteMetrics(unittest.TestCase):
    def setUp(self):
        self.plan = sample_plan()
        self.receipt = receipt_for(self.plan)

    def test_batch_rates_and_tail(self):
        report = metrics.verify(self.plan, self.receipt)
        self.assertTrue(report["front_gate"])
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(
            report["service_evidence"]
            or report["quality_evidence"]
            or report["deployment_permitted"]
        )
        self.assertEqual([b["batch"] for b in report["batches"]], [1, 5, 8, 16])
        b5 = report["batches"][1]
        result = b5["arms"]["new_optimized"]
        row = result["runs"][0]
        # Five concurrent slots complete at 5,6,7,8,9 ms after the common start.
        self.assertEqual((row["groups"], row["requests"], row["measured_ns"]), (16, 80, 144000000))
        self.assertAlmostEqual(row["tokens_per_s"], 15000 / 9)
        self.assertAlmostEqual(row["requests_per_s"], 5000 / 9)
        self.assertEqual([row[k + "_ms"]["p95"] for k in ("ttft", "tpot", "e2e")], [2, 1, 9])
        self.assertEqual(row["e2e_ms"]["p50"], 7)
        self.assertEqual(row["tpot_ms"]["n"], 80)
        self.assertEqual(result["peak_bytes"], [4096])
        self.assertEqual(b5["candidate_over_control"]["e2e_p95_ms"], 0.5)
        self.assertEqual(len(result["runs"]), 3)
        self.assertEqual(len(result["warmups"]), 1)

    def test_single_and_zero_token_are_not_zero_latency(self):
        self.plan["max_tokens"] = 1
        rec = receipt_for(self.plan)
        for prefill in (False, True):
            if prefill:
                for arm in _arms(rec):
                    for row in _requests(arm):
                        row.update(
                            tokens=0,
                            finish="prefill",
                            empty=True,
                            first_ns=None,
                            last_ns=None,
                            answer_sha256=digest([]),
                        )
            summary = metrics.verify(self.plan, rec)
            self.assertFalse(summary["front_gate"])
            arm = summary["batches"][0]["arms"]["new_native"]
            self.assertIsNone(arm["median"]["tpot_p95_ms"])
            row = arm["runs"][0]
            self.assertEqual(row["tpot_ms"]["n"], 0)
            self.assertEqual(row["finish_counts"]["prefill"], 80 if prefill else 0)
            self.assertEqual(row["single_token"], 0 if prefill else 80)
            self.assertEqual(row["ttft_ms"]["n"], 0 if prefill else 80)
            self.assertGreater(row["e2e_ms"]["p95"], 0)

    def test_invalid_plan_and_coverage(self):
        def malformed(plan):
            with self.assertRaises(ValueError):
                metrics.check_plan(plan)

        for field, value in (
            ("seed", 1),
            ("temperature", 0.5),
            ("ignore_eos", True),
            ("arrival_mode", "poisson"),
            ("max_tokens", True),
            ("repeats", 2),
            ("warmups", 0),
        ):
            malformed(dict(self.plan, **{field: value}))
        p = deepcopy(self.plan)
        p["batches"][2]["groups"][1].reverse()
        malformed(p)
        p = deepcopy(self.plan)
        p["coverage"][2]["groups"][0][-1] = p["batches"][0]["groups"][7][0]
        malformed(p)
        p = deepcopy(self.plan)
        p["coverage"][1]["padding"] -= 1
        malformed(p)
        p = deepcopy(self.plan)
        p["prompts"][digest("extra")] = digest("extra-prompt")
        malformed(p)
        for field, value in (
            ("model_sha256", digest("other")),
            ("runtime_sha256", "0" * 64),
            ("hardware_sha256", digest("machine")),
            ("devices", 2),
        ):
            p = deepcopy(self.plan)
            p["arms"]["new_optimized"][field] = value
            malformed(p)
        p = sample_plan(scope="offline_engine")
        p["arms"]["old_best"]["evidence"] = {"synthetic": True}
        malformed(p)

    def test_supplement_cannot_enable_old_best_and_comparison_is_suppressed(self):
        tail = receipt_for(self.plan, section="coverage")
        report = metrics.verify(self.plan, tail, section="coverage")
        self.assertTrue(report["output_consistent"])
        self.assertFalse(report["front_gate"])
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual([b["padding"] for b in report["batches"]], [0, 4, 7, 15])
        for b in report["batches"]:
            self.assertEqual(set(b["candidate_over_control"].values()), {None})
        with self.assertRaises(ValueError):
            metrics.verify(self.plan, tail)
        with self.assertRaises(ValueError):
            metrics.check_stage(self.plan, "old_best", section="coverage", prior=tail)
        with self.assertRaises(ValueError):
            metrics.check_stage(self.plan, "old_best", prior=tail)

    def test_primary_and_coverage_replay_for_each_control(self):
        first = self.receipt
        last = receipt_for(self.plan, control="old_best", prior=first)
        tail = receipt_for(self.plan, section="coverage")
        second_tail = receipt_for(self.plan, control="old_best", prior=first, section="coverage")
        for main, supplement, prior in ((first, tail, None), (last, second_tail, first)):
            report = metrics.verify_coverage(self.plan, main, supplement, prior=prior)
            self.assertTrue(report["paired_coverage"])
            self.assertFalse(report["full_chain"])
            self.assertTrue(
                report["combined_output_consistent"] and report["combined_all_nonempty_stops"]
            )
            self.assertFalse(report["front_gate"])
            self.assertEqual(report["covered_requests"], 81)
            self.assertEqual(report["main_sha256"], digest(main))
            self.assertEqual(report["main_prior_sha256"], digest(prior) if prior else None)
            self.assertEqual(report["control"], main["control"])
        for args in ((last, tail, first), (first, second_tail, None), (last, second_tail, None)):
            with self.assertRaises(ValueError):
                metrics.verify_coverage(self.plan, args[0], args[1], prior=args[2])

    def test_four_receipts_cover_357_synthetic_ids_and_check_prior_tail(self):
        plan = sample_plan(primary=320, extra=37)
        first = receipt_for(plan)
        earlier = receipt_for(plan, section="coverage")
        main = receipt_for(plan, control="old_best", prior=first)
        tail = receipt_for(plan, control="old_best", prior=first, section="coverage")

        def replay():
            return metrics.verify_coverage(plan, main, tail, prior=first, prior_coverage=earlier)

        full = replay()
        self.assertTrue(full["full_chain"] and full["combined_output_consistent"])
        self.assertEqual(full["covered_requests"], 357)
        self.assertEqual(full["prior_coverage_sha256"], digest(earlier))
        self.assertEqual([b["padding"] for b in full["batches"]], [0, 3, 3, 11])
        self.assertEqual(
            [b["arms"]["old_best"]["runs"][0]["groups"] for b in full["batches"]], [37, 8, 5, 3]
        )
        # All new-optimized tail outputs agree with each other, yet differ from
        # the corresponding native data seen only in the first supplemental run.
        key = plan["coverage"][0]["groups"][0][0]
        for arm in _arms(tail, "new_optimized"):
            for row in _requests(arm):
                if row["request_sha256"] == key:
                    row["answer_sha256"] = digest([4, 5, 6])
        self.assertTrue(
            metrics.verify(plan, tail, section="coverage", prior=first)["output_consistent"]
        )
        with self.assertRaisesRegex(ValueError, "candidate changed"):
            replay()

    def test_prior_coverage_on_same_clock_with_unique_activations(self):
        first = self.receipt
        earlier = receipt_for(self.plan, section="coverage")
        main = receipt_for(self.plan, control="old_best", prior=first)
        tail = receipt_for(self.plan, control="old_best", prior=first, section="coverage")
        with self.assertRaises(ValueError):
            metrics.verify_coverage(self.plan, first, earlier, prior_coverage=earlier)
        arm = next(_arms(earlier))
        row = next(_requests(next(_arms(earlier, "new_optimized"))))
        row["finish"] = "length"
        report = metrics.verify_coverage(self.plan, main, tail, prior=first, prior_coverage=earlier)
        self.assertTrue(report["full_chain"])
        self.assertFalse(
            report["combined_all_nonempty_stops"] or report["combined_output_consistent"]
        )
        arm["activation_sha256"] = next(_arms(main))["sample_sha256"]
        with self.assertRaisesRegex(ValueError, "reused"):
            metrics.verify_coverage(self.plan, main, tail, prior=first, prior_coverage=earlier)

    def test_paired_coverage_checks_clock_reuse_and_padding_against_primary(self):
        tail = receipt_for(self.plan, section="coverage")
        for arm in _arms(tail):
            for row in _requests(arm):
                if row["request_sha256"] == self.plan["batches"][0]["groups"][0][0]:
                    row["answer_sha256"] = digest([3, 5, 7])
        self.assertTrue(metrics.verify(self.plan, tail, section="coverage")["output_consistent"])
        report = metrics.verify_coverage(self.plan, self.receipt, tail)
        self.assertFalse(report["combined_output_consistent"])
        first = next(_arms(tail))
        pin = first["sample_sha256"]
        first["sample_sha256"] = next(_arms(self.receipt))["activation_sha256"]
        with self.assertRaises(ValueError):
            metrics.verify_coverage(self.plan, self.receipt, tail)
        first["sample_sha256"] = pin
        first["groups"][0]["start_ns"] = 1000
        with self.assertRaises(ValueError):
            metrics.verify_coverage(self.plan, self.receipt, tail)

    def test_metadata_does_not_make_identical_arms_independent(self):
        native = self.plan["arms"]["new_native"]
        for name, key in (("old_best", "model_sha256"), ("new_optimized", "runtime_sha256")):
            p = deepcopy(self.plan)
            p["arms"][name].update(label=name, **{key: native[key]})
            with self.assertRaises(ValueError):
                metrics.check_plan(p)

    def test_no_mixed_clocks_unbound_pins_or_partial_groups(self):
        rec = self.receipt
        a, b = rec["batches"][0]["rounds"][0]
        first = a["groups"][0]
        row = first["requests"][0]
        for obj, key, value in (
            (rec, "scope", "offline_engine"),
            (rec, "plan_sha256", digest("elsewhere")),
            (rec["batches"][0], "batch", True),
            (a, "quiescent", 1),
            (a, "released", False),
            (a, "arm_sha256", b["arm_sha256"]),
            (b, "activation_sha256", a["sample_sha256"]),
            (a, "peak_bytes", [0]),
            (a, "peak_bytes", None),
            (a, "peak_bytes", [1, 2]),
            (first, "requests", []),
            (a["groups"][1], "start_ns", row["end_ns"] - 1),
            (row, "request_sha256", digest("swap")),
            (row, "prompt_sha256", digest("swap")),
            (row, "input_tokens", 33),
            (row, "arrival_ms", 0),
            (row, "start_ns", first["start_ns"]),
            (row, "first_ns", first["start_ns"]),
            (row, "last_ns", row["first_ns"]),
            (row, "tokens", 1),
            (row, "tokens", 0),
            (row, "tokens", 9),
            (row, "end_ns", row["last_ns"] - 1),
            (row, "tokens", False),
            (row, "answer_sha256", digest([])),
            (row, "finish", "prefill"),
        ):
            with self.subTest(key=key, value=value):
                old = obj.copy()
                obj[key] = value
                with self.assertRaises(ValueError):
                    metrics.verify(self.plan, rec)
                obj.clear()
                obj.update(old)
        rec["batches"][0]["rounds"][1].reverse()
        with self.assertRaises(ValueError):
            metrics.verify(self.plan, rec)

    def test_cpu_scope_is_diagnostic(self):
        plan = sample_plan("cpu_diagnostic")
        rec = receipt_for(plan)
        result = metrics.verify(plan, rec)
        self.assertFalse(result["front_gate"])
        self.assertIsNone(result["batches"][0]["arms"]["new_native"]["peak_bytes"])
        with self.assertRaises(ValueError):
            metrics.check_stage(plan, "old_best", prior=rec)
        next(_arms(rec))["peak_bytes"] = [1]
        with self.assertRaises(ValueError):
            metrics.verify(plan, rec)

    def test_equal_to_cap_is_not_a_proven_natural_stop(self):
        self.plan["max_tokens"] = 3
        rec = receipt_for(self.plan)
        out = metrics.verify(self.plan, rec)
        self.assertFalse(out["front_gate"])
        self.assertFalse(out["all_nonempty_stops"])
        arm = out["batches"][0]["arms"]["new_native"]
        self.assertEqual(arm["runs"][0]["at_limit"], 80)

    def test_repeat_text_is_a_distinct_request_but_not_a_free_output(self):
        first, second = list(self.plan["prompts"])[:2]
        self.plan["prompts"][second] = self.plan["prompts"][first]
        rec = receipt_for(self.plan)
        for arm in _arms(rec):
            for row in _requests(arm):
                if row["request_sha256"] == second:
                    row["answer_sha256"] = digest([9, 8, 7])
        out = metrics.verify(self.plan, rec)
        self.assertFalse(out["front_gate"])
        self.assertFalse(out["output_consistent"])
        self.assertEqual(out["batches"][0]["arms"]["new_native"]["runs"][0]["requests"], 80)

    def test_warmups_ignored_for_timing_but_not_for_output(self):
        warm = next(_arms(self.receipt, "new_native"))
        warm["peak_bytes"] = [9999]
        for row in _requests(warm):
            row["first_ns"] -= 1_000_000
        report = metrics.verify(self.plan, self.receipt)
        arm = report["batches"][0]["arms"]["new_native"]
        self.assertTrue(report["front_gate"])
        self.assertEqual(arm["median"]["ttft_p95_ms"], 4)
        self.assertEqual(arm["peak_bytes"], [4096])
        next(_requests(warm))["answer_sha256"] = digest([2, 3, 1])
        report = metrics.verify(self.plan, self.receipt)
        self.assertFalse(report["front_gate"] or report["output_consistent"])
        with self.assertRaises(ValueError):
            metrics.check_stage(self.plan, "old_best", prior=self.receipt)

    def test_nonstop_and_empty_diagnostics(self):
        row = next(_requests(self.receipt["batches"][0]["rounds"][1][0]))
        for finish in ("length", "error", "stop"):
            row.update(finish=finish, empty=finish == "stop")
            report = metrics.verify(self.plan, self.receipt)
            self.assertFalse(report["all_nonempty_stops"] or report["front_gate"])
            example = report["batches"][0]["arms"]["new_optimized"]["runs"][0]
            self.assertEqual(example["finish_counts"][finish], 80 if finish == "stop" else 1)

    def test_one_unstable_or_regressing_width_blocks_gate(self):
        rounds = self.receipt["batches"][1]["rounds"]
        for row in _requests(rounds[1][0]):
            row["first_ns"] -= 500000
        report = metrics.verify(self.plan, self.receipt)
        self.assertFalse(report["front_gate"])
        self.assertIn("new_optimized.unstable.ttft_p95_ms", report["batches"][1]["reasons"])
        for pair in rounds:
            for arm in pair:
                for group in arm["groups"]:
                    for row in group["requests"]:
                        if arm["name"] == "new_native":
                            row["first_ns"] = group["start_ns"] + 1_000_000
                        else:
                            row["first_ns"] = group["start_ns"] + 2_000_000
        report = metrics.verify(self.plan, self.receipt)
        self.assertFalse(report["front_gate"])
        self.assertIn("regression.ttft_p95_ms", report["batches"][1]["reasons"])

    def test_cross_model_replays_prior_and_checks_freshness(self):
        rec = receipt_for(self.plan, control="old_best", prior=self.receipt)
        for arm in _arms(rec, "old_best"):
            for row in _requests(arm):
                row.update(input_tokens=34, answer_sha256=digest([1, 1, 3]))
        with self.assertRaises(ValueError):
            metrics.verify(self.plan, rec)
        report = metrics.verify(self.plan, rec, prior=self.receipt)
        b = report["batches"][1]
        self.assertFalse(report["front_gate"] or b["same_tokenizer"])
        self.assertEqual(b["arms"]["old_best"]["runs"][0]["input_tokens"]["p50"], 34)
        self.assertIsNone(b["candidate_over_control"]["tokens_per_s"])
        self.assertIsNone(b["candidate_over_control"]["tpot_p95_ms"])
        self.assertEqual(b["candidate_over_control"]["requests_per_s"], 2)
        self.assertEqual(b["candidate_over_control"]["e2e_p95_ms"], 0.5)
        bad = next(_arms(rec))
        pin = bad["sample_sha256"]
        bad["sample_sha256"] = next(_arms(self.receipt))["activation_sha256"]
        with self.assertRaises(ValueError):
            metrics.verify(self.plan, rec, prior=self.receipt)
        bad["sample_sha256"] = pin
        next(_requests(next(_arms(rec, "new_optimized"))))["answer_sha256"] = digest([3, 3, 3])
        with self.assertRaises(ValueError):
            metrics.verify(self.plan, rec, prior=self.receipt)

    def test_same_tokenizer_must_keep_same_input_even_between_stages(self):
        self.plan["arms"]["old_best"]["tokenizer_sha256"] = self.plan["arms"]["new_native"][
            "tokenizer_sha256"
        ]
        prior = receipt_for(self.plan)
        rec = receipt_for(self.plan, control="old_best", prior=prior)
        next(_requests(next(_arms(rec))))["input_tokens"] = 34
        with self.assertRaises(ValueError):
            metrics.verify(self.plan, rec, prior=prior)


if __name__ == "__main__":
    unittest.main()
