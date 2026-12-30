"""Paired mixed traffic tests with local callbacks only, all measurements synthetic."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import switch_joint_cases as base
import switch_joint_evidence as evidence
import switch_space
import switch_memory
import switch_joint_contract as jc
from switch_trial import digest


class MixedTraffic(unittest.TestCase):
    def setUp(self):
        f = self.f = base.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["traffic"] = [
            dict(
                workload_sha256=digest(w),
                concurrency=len(times),
                arrivals_ms=times,
                cache_hit_rate=0.5,
            )
            for w, times in zip(f.case["workloads"], ([0, 24], [0, 8, 16]))
        ]
        self.f.policy["case_sha256"] = digest(f.case)
        self.seen = []

    @contextmanager
    def activate(self, arm, cfg, sid):
        self.seen.append(arm)
        self.cache = cfg["prefix_cache"]
        proof = dict(
            activation=cfg,
            sample_id=sid,
            runtime_sha256=self.f.policy["runtime_sha256"],
            rank_proofs={str(k): digest([sid, k]) for k in range(4)},
        )
        try:
            yield proof
        finally:
            proof.update(released=True)

    def collect(self, stream, max_requests=40, timeout_s=2):
        f = self.f
        request = f.plan()["decision"]["request"]
        return evidence.collect(
            f.case,
            f.policy,
            request,
            f.ref,
            self.activate,
            stream,
            profile=f.profile,
            root=f.root,
            attempt_dir=f.root,
            max_requests=max_requests,
            timeout_s=timeout_s,
        )

    def stream(self, i, key, sid, deadline, stop, *, include_cache=True):
        yield dict(token_id=1)
        time.sleep(0.001)
        yield dict(token_id=2)
        n = self.f.case["workloads"][i]["input_tokens"]
        finish = dict(
            id=key,
            sample_id=sid,
            finish="stop",
            input_tokens=n,
            prompt_sha256=self.f.ref[i][key]["prompt_sha256"],
        )
        if include_cache:
            finish["cached_tokens"] = (n // 2) * self.cache
        yield finish

    def test_batch_receipt_is_not_evidence_of_a_mixed_trace(self):
        f = self.f
        req = f.plan()["decision"]["request"]
        with self.assertRaisesRegex(ValueError, "protocol|contract"):
            f.plan([f.simulate(req)])

    def test_request_ceiling_uses_all_offered_arrivals_before_activation(self):
        # The old batch collector charges 32 requests. This trace requires 40.
        with self.assertRaisesRegex(ValueError, "budget"):
            self.collect(lambda *a: self.stream(*a, include_cache=False), max_requests=32)
        self.assertEqual(self.seen, [])

    def configure(self):
        f = self.f
        f.case["baseline"]["prefix_cache"] = 1
        f.case["space"]["prefix_cache"] = [1]
        f.case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=100000)
        f.space = switch_space.enumerate_space(f.case)
        f.ref[0].append(dict(id=1, prompt_sha256=digest([0, 1]), answer_sha256=digest([1, 2])))
        f.policy.update(references=list(map(digest, f.ref)), case_sha256=digest(f.case))
        return f

    def test_one_clock_and_one_activation_per_arm_with_cache_and_budget(self):
        f = self.configure()
        receipt = self.collect(self.stream)
        self.assertEqual(receipt["protocol"], jc.ARRIVALS)
        self.assertEqual(len(receipt["cells"]), 1)
        self.assertEqual(len(self.seen), 8)
        row = f.plan([receipt])
        obs = row["observations"][0]
        self.assertLess(row["decision"]["estimated_card_seconds_left"], 100000)
        self.assertEqual(obs["hard_failures"], [])
        self.assertEqual(len(obs["wall"]["control"]), 3)
        requests = receipt["cells"][0]["pairs"][1][1]["requests"]
        self.assertEqual([len(g) for g in requests], [2, 3])
        wall = max(r["arrival_ms"] + r["end_ms"] for g in requests for r in g)
        self.assertAlmostEqual(obs["wall"]["control"][0]["throughput_tps"], 10000 / wall)
        self.assertGreater(wall, 24)
        for cell in obs["cells"]:
            for arm in cell["trace"].values():
                self.assertEqual([v["cache_hit_rate"] for v in arm], [0.5] * 3)
        self.assertFalse(row["deployment_permitted"])

    def test_mixed_receipt_rejects_missing_clock_and_late_or_cached_forgery(self):
        f = self.configure()
        receipt = self.collect(self.stream)
        for key, value in (
            ("arrival_ms", 0),
            ("dispatch_ms", 0),
            ("dispatch_ms", 1e6),
            ("end_ms", 3600001),
            ("cached_tokens", 0),
            ("cached_tokens", True),
            ("cached_tokens", 4097),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                altered = deepcopy(receipt)
                altered["cells"][0]["pairs"][1][1]["requests"][0][1][key] = value
                f.plan([altered])
        for option in ("missing", "fewer", "protocol"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                altered = deepcopy(receipt)
                requests = altered["cells"][0]["pairs"][2][0]["requests"]
                if option == "missing":
                    requests[0][1].pop("cached_tokens")
                elif option == "fewer":
                    requests[0].pop()
                else:
                    altered["protocol"] = jc.PROTOCOL
                f.plan([altered])

    def test_invalid_window_rejected_before_activation(self):
        self.configure()
        with self.assertRaisesRegex(ValueError, "window"):
            self.collect(self.stream, timeout_s=0.020)
        self.assertFalse(self.seen)
        with self.assertRaisesRegex(ValueError, "arrival arm"):
            self.collect(lambda *a: self.stream(*a, include_cache=False))
        self.assertEqual(len(self.seen), 1)

    def test_mixed_ledger_proposal_checks_aggregate_and_hides_raw_trace(self):
        # Exercise only the service data contract inside a temporary unit-test ledger.
        f = self.configure()
        f.profile["synthetic"] = False
        f.policy.update(
            scope="service",
            runtime_sha256=digest("local service contract runtime"),
            attestation_sha256=digest("unit binding"),
        )
        receipt = self.collect(self.stream)
        scored = f.plan([receipt])
        cfg = scored["requests"][0]["treatment"]
        item = evidence.proposal(
            f.case, f.policy, f.profile, scored["requests"][0], scored["observations"][0]
        )
        self.assertEqual(item["protocol"]["name"], jc.ARRIVALS)
        self.assertNotIn("arrivals_ms", str(item))
        self.assertNotIn("prompt_sha256", str(item))
        # A duration called post_dispatch_ms is safe. The absolute dispatch clock stays private.
        self.assertNotIn("'dispatch_ms':", str(item))
        self.assertIn("'post_dispatch_ms':", str(item))
        self.assertNotIn("arrival_steps", str(item))
        self.assertEqual(
            item["protocol"]["arrival_tail_sha256"], evidence.tail.pin(item["results"])
        )
        for mutation in ("pin", "summary", "bad_delay", "cohort", "request"):
            altered = deepcopy(item)
            data = altered["results"]
            panel = data["arrival_tail"]
            group = panel["groups"][0]
            if mutation == "pin":
                del altered["protocol"]["arrival_tail_sha256"]
            else:
                if mutation == "summary":
                    panel["pooled"][0]["margin"] += 1
                elif mutation == "bad_delay":
                    group["control"][0][0][1] = group["control"][0][0][0] + 1
                elif mutation == "cohort":
                    group["band"] += 1
                else:
                    panel["traced"] = True
                altered["protocol"]["arrival_tail_sha256"] = evidence.tail.pin(data)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                switch_memory._samples(altered)
        stripped = deepcopy(item["results"])
        del stripped["arrival_tail"]
        with self.assertRaisesRegex(ValueError, "missing arrival tail"):
            evidence.proposal(f.case, f.policy, f.profile, scored["requests"][0], stripped)
        self.assertEqual(len(item["artifacts"]), 2)
        # A fabricated wall time can be self-consistent with its own TPS while
        # contradicting the original class windows. Reject even non-median edits.
        bad = deepcopy(item["results"])
        for r in bad["wall"]["treatment"]:
            r["wall_ms"] /= 1000
            r["throughput_tps"] = 1000 * r["tokens"] / r["wall_ms"]
        with self.assertRaisesRegex(ValueError, "wall"):
            jc.validate_trace(item["protocol"], bad)
        for key in ("protocol", "rate", "clock", "signature", "scope", "trace"):
            altered = deepcopy(item)
            p = altered["protocol"]
            data = altered["results"]
            if key == "protocol":
                p["name"] = "joint-unknown"
            elif key == "clock":
                data["wall"]["treatment"][1]["wall_ms"] += 1
            elif key == "rate":
                data["cells"][0]["trace"]["control"][0]["cache_hit_rate"] = 0
            elif key == "scope":
                p["scope"] = "offline"
            elif key == "signature":
                p["traffic"]["batch_timeout_ms"] += 1
            else:
                p["name"] = jc.PROTOCOL
            with self.subTest(key=key), self.assertRaises(ValueError):
                switch_memory._samples(altered)
        self.assertEqual(len(switch_memory._samples(item)), 1)
        new = dict(f.case, batch_timeout_ms=1)
        self.assertNotEqual(
            item["environment"], evidence.memory_target(new, f.policy, f.profile, cfg)
        )
        with self.assertRaises(FileExistsError):
            self.collect(self.stream)
        self.assertEqual(len(self.seen), 8)
