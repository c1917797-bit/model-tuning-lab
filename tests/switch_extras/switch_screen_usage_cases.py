"""Reconcile synthetic receipts in memory. No engine, device, timer or lease."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_joint_cases as fixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_joint_contract as jc
    import switch_joint_evidence as evidence
    import switch_screen_usage as usage
    import switch_traffic as traffic
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _fixed():
    # Use the same two workloads and rates as switch_budget_cases.BudgetCases.
    f = fixtures.Decisions()
    f.case = fixtures.joint.load(fixtures.joint.CONFIG)
    f.case["workloads"] = [
        dict(input_tokens=q, output_tokens=d, batch=b, weight=w)
        for q, d, b, w in ((4096, 16, 1, 0.6), (512, 256, 3, 0.4))
    ]
    f.case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=700)
    f.ref = [
        [
            dict(id=j, prompt_sha256=digest([i, j]), answer_sha256=digest([1, 2]))
            for j in range(w["batch"])
        ]
        for i, w in enumerate(f.case["workloads"])
    ]
    f.policy = dict(
        scope="offline",
        references=list(map(digest, f.ref)),
        repeats=3,
        output_mode="natural",
        runtime_sha256=digest("cpu example"),
        ttft_ratio=1.0,
        tpot_ratio=1.0,
        throughput_ratio=1.0,
    )
    base = f.case["baseline"]
    treatment = dict(base, prefill_chunk=512)
    req = dict(
        case_sha256=digest(f.case), control=base, treatment=treatment, candidate=digest(treatment)
    )
    return f, req, f.simulate(req, (2, 2))


def _arrivals():
    f, req, _ = _fixed()
    case = f.case
    case["price"]["reprofile_s"] = 2
    case["traffic"] = [
        dict(workload_sha256=digest(w), concurrency=len(at), arrivals_ms=at, cache_hit_rate=0)
        for w, at in zip(case["workloads"], ([100, 124], [100, 108, 116]))
    ]
    f.ref[0].append(dict(id=1, prompt_sha256=digest([0, 1]), answer_sha256=digest([1, 2])))
    f.policy["references"] = list(map(digest, f.ref))
    req["treatment"] = dict(req["treatment"], tp=2)
    req.update(case_sha256=digest(case), candidate=digest(req["treatment"]))
    receipt = f.simulate(req, (2, 2))
    first, second = receipt["cells"]
    for pair_a, pair_b in zip(first["pairs"], second["pairs"]):
        for arm, other in zip(pair_a, pair_b):
            if arm["arm"] != "control":
                arm["rank_proofs"] = {k: arm["rank_proofs"][k] for k in ("0", "1")}
            arm["requests"] = [arm["requests"], other["requests"]]
            for trace, group in zip(case["traffic"], arm["requests"]):
                for row, at in zip(group, trace["arrivals_ms"]):
                    row.update(arrival_ms=at, dispatch_ms=at + 1, cached_tokens=0)
    first.update(workload_sha256=digest(case["workloads"]), reference=f.ref)
    receipt.update(protocol=jc.ARRIVALS, cells=[first])
    return f, req, receipt


def _slow(receipt):
    for cell in receipt["cells"]:
        for pair in cell["pairs"]:
            for arm in pair:
                for row in arm["requests"]:
                    for k in ("first_ms", "last_ms", "end_ms"):
                        row[k] *= 2000
    return receipt


class ScreenUsage(unittest.TestCase):
    def assess(self, f, req, receipt):
        old = deepcopy((f.case, req, receipt))
        quote = traffic.cost(f.case, req["treatment"], f.policy["repeats"])
        obs = evidence.verify(f.case, f.policy, req, receipt, set())
        report = usage.assess(f.case, req, receipt, quote)
        self.assertEqual((f.case, req, receipt), old)
        return obs, report

    def test_exact_card_nanoseconds_and_invalid_charges(self):
        for seconds, ns in (
            (0, 0),
            (7, 7_000_000_000),
            (344.576, 344_576_000_000),
            (1e-12, 1),
            (1.0000000001, 1_000_000_001),
        ):
            self.assertEqual(usage.ceil_ns(seconds), ns)
        for bad in (False, True, None, -1, float("inf"), float("nan"), "7", 10**400):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                usage.ceil_ns(bad)

    def test_1152_seconds_is_already_over_700_even_before_setup(self):
        f, req, receipt = _fixed()
        obs, report = self.assess(f, req, _slow(receipt))
        self.assertFalse(obs["screening_pass"])
        self.assertEqual(report["quoted_ns"], 344_576_000_000)
        # Two serial workloads, four rounds, 12s control + 24s treatment on four cards.
        self.assertEqual(report["observed_floor_ns"], 1152 * 10**9)
        self.assertEqual(report["declared_overhead_ns"], 64 * 10**9)
        self.assertEqual(report["charged_ns"], 1216 * 10**9)
        self.assertEqual(report["by_arm"]["treatment"]["warmup_floor_ns"], 192 * 10**9)
        self.assertGreater(report["charged_ns"], usage.ceil_ns(f.case["price"]["card_seconds"]))

    def test_planner_replays_original_windows_and_stops_before_a_second_trial(self):
        f, _, _ = _fixed()
        profile = fixtures.switch_profile.analyze(
            fixtures.joint.EXAMPLES / "communication", expected_ranks=4
        )
        policy = dict(fixtures.joint.defaults(f.case, profile), **f.policy)
        space = fixtures.switch_space.enumerate_space(f.case)
        args = f.case, space, profile, policy
        with patch.object(fixtures.switch_memory, "inventory", return_value=[]):
            step = fixtures.rank.plan(*args)["decision"]
            rec = _slow(f.simulate(step["request"], (2, 2)))
            result = fixtures.rank.plan(*args, [rec])
        self.assertFalse(result["observations"][0]["screening_pass"])
        decision = result["decision"]
        self.assertEqual((decision["action"], decision["remaining"]), ("budget_review", 0))
        self.assertNotIn("request", decision)
        self.assertEqual(decision["screen_budget"]["overrun_ns"], 516 * 10**9)
        self.assertFalse(decision["screen_budget"]["measured_lease"])

    def test_fast_measurements_never_refund_the_quote_or_erase_hard_failures(self):
        f, req, receipt = _fixed()
        receipt["cells"][0]["pairs"][0][1]["requests"][0]["finish"] = "length"
        obs, report = self.assess(f, req, receipt)
        self.assertIn("termination", obs["hard_failures"])
        self.assertEqual(report["observed_floor_ns"], 576_000_000)
        self.assertEqual(report["charged_ns"], report["quoted_ns"])

    def test_mixed_uses_latest_completion_once_and_each_arms_own_topology(self):
        f, req, receipt = _arrivals()
        _, report = self.assess(f, req, receipt)
        # Control ends at 124+6 ms and treatment at 124+12 ms. Initial wait counts.
        a, b = (report["by_arm"][k] for k in ("control", "treatment"))
        self.assertEqual((a["cards"], b["cards"], a["activations"], b["activations"]), (4, 2, 4, 4))
        self.assertEqual(a["warmup_floor_ns"], 520_000_000)
        self.assertEqual(b["warmup_floor_ns"], 272_000_000)
        self.assertEqual(report["observed_floor_ns"], 3_168_000_000)
        self.assertEqual(report["declared_overhead_ns"], 28 * 10**9)
        self.assertEqual(report["charged_ns"], report["quoted_ns"])

    def test_no_rounding_each_stream_or_rank_separately(self):
        f, req, receipt = _fixed()
        for cell in receipt["cells"]:
            for pair in cell["pairs"]:
                for arm in pair:
                    for row in arm["requests"]:
                        row["end_ms"] = 12.00000001
        _, report = self.assess(f, req, receipt)
        self.assertEqual(report["observed_floor_ns"], 768_000_001)

    def test_drifted_binding_partial_arms_or_unpriced_inputs_do_not_lower_the_bill(self):
        f, req, receipt = _fixed()
        for alter in (
            lambda c, r: c.pop("price"),
            lambda c, r: r.update(request_sha256=digest("another request")),
            lambda c, r: r["cells"].pop(),
            lambda c, r: r["cells"][0]["pairs"].pop(),
            lambda c, r: r["cells"][0]["pairs"][0].pop(),
            lambda c, r: r["cells"][0]["pairs"][0][1]["rank_proofs"].pop("1"),
            lambda c, r: r["cells"][0]["pairs"][0][0]["requests"][0].update(end_ms=float("nan")),
        ):
            case, copy = deepcopy((f.case, receipt))
            alter(case, copy)
            with self.assertRaises(ValueError):
                usage.assess(case, req, copy, 344.576)


if __name__ == "__main__":
    unittest.main()
