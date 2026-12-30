"""Reconcile synthetic fixed receipts with real local CPU-only Meter journals."""

from copy import deepcopy
from pathlib import Path
import json
import sys
import time
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_concurrent_budget_cases as fixed
    import switch_concurrent_link as link
    from switch_trial import digest


def _fixed(plan, service):
    # Compress the fixture's synthetic stage gaps so the four leases precede
    # the current monotonic clock even on a freshly booted test host.
    records = fixed.paid.receipts(plan)
    start = 1000
    for i, record in enumerate(records):
        if i >= 2:
            record["prior_sha256"] = digest(records[0])
        for arm in fixed.paid.samples._arms(record):
            for group in arm["groups"]:
                base = group["start_ns"]
                group["start_ns"] = start
                for row in group["requests"]:
                    for key in ("first_ns", "last_ns", "end_ns"):
                        row[key] = start + (row[key] - base) // 10000
                start = group["requests"][-1]["end_ns"]
        start += 1000
    ledger = fixed.tasks.closed(fixed.paid.example_ledger(plan, records))
    clock = ledger["clock_sha256"] = link.leases._clock("cpu_test")
    for lease in ledger["leases"]:
        lease["clock_sha256"] = clock
    args = dict(
        plan=plan,
        price=fixed.paid.example_price(plan),
        receipts=records,
        ledger=ledger,
        limit_ns=service + 10**16,
    )
    manifest = fixed.tasks.register(args, args["limit_ns"])
    manifest["clock_sha256"] = clock
    bill = fixed.tasks.run(args, manifest)
    if bill["completed_sections"] != 4 or bill["task"]["outstanding_ns"] != service:
        raise AssertionError("incomplete fixed prefix or changed service reserve")
    return manifest


class ServiceLink(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Inputs(fixed.ConcurrentBudget):
            pass

        Inputs.setUpClass()
        cls.plan = Inputs.entry["plan"]
        cls.reserve = Inputs.service
        cls.fixed = _fixed(cls.plan, cls.reserve)

    def setUp(self):
        self.manifest = deepcopy(self.fixed)
        self.f = fixed.online.Leases()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.f.plan = self.plan
        self.f.rule = fixed.online.approved(self.plan)
        self.grant = self.f.grant
        self.grant.update(
            review_sha256=digest(self.f.rule),
            limit_ns=self.reserve,
            allocation_sha256=link.allocation(self.plan, self.manifest),
        )

    def run_cpu(self, n=1):
        with patch.object(link.host.client, "request", side_effect=AssertionError):
            report = self.f.resume(sessions=n)
        proof = dict(
            root=str(self.f.root.resolve()),
            grant=self.grant,
            grant_sha256=digest(self.grant),
            head_sha256=report["head_sha256"],
        )
        return proof, report

    def test_partial_and_restarted_prefix_match_report_without_claiming_service(self):
        proof, first = self.run_cpu()
        summary = link.verify(self.plan, self.manifest, proof)
        self.assertEqual(summary["status"], "pending")
        self.assertEqual(summary["report_sha256"], digest(first))
        ledger = self.f.root / self.grant["allocation_sha256"] / "00000000.json"
        lease = json.loads(ledger.read_bytes())["state"]["closed"][0]["lease"]
        self.assertEqual(
            summary["proofs"],
            sorted(link.fingerprint(lease[k]) for k in ("lease_sha256", "release_sha256")),
        )
        for k, bad in (
            ("head_sha256", digest("foreign")),
            ("settled_card_ns", 0),
            ("status", "passed"),
        ):
            with self.assertRaises(ValueError):
                link.verify(self.plan, self.manifest, proof, previous=dict(summary, **{k: bad}))
        proof2, current = self.run_cpu(5)
        with patch.object(link.host, "replay", wraps=link.host.replay) as replay:
            updated = link.verify(self.plan, self.manifest, proof2, previous=summary)
            self.assertEqual(replay.call_count, 1)
        self.assertEqual(updated["status"], "pending")
        self.assertEqual((updated["sessions"], updated["required_sessions"]), (6, 48))
        self.assertEqual(updated["report_sha256"], digest(current))
        self.assertEqual(updated["comparisons"], current["comparisons"])
        self.assertEqual(len(updated["comparisons"]), 1)
        self.assertEqual(len(set(updated["proofs"])), 12)
        self.assertTrue(set(summary["proofs"]) < set(updated["proofs"]))
        self.assertEqual(updated["task_sha256"], digest(self.manifest))
        self.assertGreater(updated["end_ns"], summary["end_ns"])
        self.assertGreater(updated["settled_card_ns"], summary["settled_card_ns"])
        self.assertEqual(updated, link.verify(self.plan, self.manifest, proof2, previous=updated))
        with self.assertRaises(ValueError):
            link.verify(self.plan, self.manifest, proof)

    def test_failed_service_is_charged_and_cannot_continue(self):
        self.f.fault = "timeout"
        proof, report = self.run_cpu()
        result = link.verify(self.plan, self.manifest, proof)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure"], "timeout")
        self.assertEqual(result["diagnostic"], report["diagnostic"])
        self.assertGreater(result["settled_card_ns"], 0)
        self.assertEqual(report, self.f.resume())
        self.assertEqual(len(self.f.handles), 1)

    def test_proof_cannot_carry_scores_or_move_between_tasks(self):
        proof, _ = self.run_cpu()
        other = dict(self.manifest, price_sha256=digest("other"))
        with self.assertRaises(ValueError):
            link.verify(self.plan, other, proof)
        for fault in (
            dict(root="relative"),
            dict(online_passed=True),
            dict(report={}),
            dict(head_sha256=digest("unknown")),
            dict(grant_sha256=digest("stale")),
        ):
            with self.assertRaises(ValueError):
                link.verify(self.plan, self.manifest, dict(proof, **fault))
        folder = link.host._records(self.f.root, self.grant)
        path = folder / "00000000.json"
        raw = json.loads(path.read_bytes())
        raw["rows"][0]["tokens"] += 1
        path.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            link.verify(self.plan, self.manifest, proof)
        path.unlink()
        with self.assertRaises(ValueError):
            link.verify(self.plan, self.manifest, proof)

    def test_grant_must_match_exact_reserve_and_four_stage_task(self):
        self.assertEqual(
            link.check_grant(self.plan, self.manifest, self.grant, digest(self.grant)), self.f.rule
        )
        self.assertEqual(
            self.grant["allocation_sha256"],
            digest(
                [
                    "switch-concurrent-allocation/v1",
                    self.manifest["allocation_sha256"],
                    digest(self.manifest),
                    digest(self.f.rule),
                ]
            ),
        )
        for fault in (
            dict(allocation_sha256=self.manifest["allocation_sha256"]),
            dict(limit_ns=self.reserve - 1),
            dict(limit_ns=self.reserve + 1),
            dict(scope="ascend"),
            dict(hardware_sha256=digest("other")),
            dict(resources=[0]),
            dict(review_sha256=digest("other")),
        ):
            grant = dict(self.grant, **fault)
            with self.assertRaises(ValueError):
                link.check_grant(self.plan, self.manifest, grant, digest(grant))
        for fault in (
            dict(leases=self.manifest["leases"][:-1]),
            dict(limit_ns=self.reserve),
            dict(benchmark_limit_ns=self.reserve),
            dict(plan_sha256=digest("other")),
        ):
            task = dict(self.manifest, **fault)
            grant = dict(self.grant, allocation_sha256=link.allocation(self.plan, task))
            with self.assertRaises(ValueError):
                link.check_grant(self.plan, task, grant, digest(grant))
        for key in ("lease_sha256", "release_sha256"):
            task = deepcopy(self.manifest)
            task["leases"][-1][key] = task["leases"][0]["release_sha256"]
            grant = dict(self.grant, allocation_sha256=link.allocation(self.plan, task))
            with self.assertRaisesRegex(ValueError, "reused lease"):
                link.check_grant(self.plan, task, grant, digest(grant))

    def test_different_boot_or_overlapping_final_receipt(self):
        for fault in ("clock", "overlap"):
            task = deepcopy(self.manifest)
            if fault == "clock":
                task["clock_sha256"] = digest("different boot")
            else:
                task["leases"][-1]["end_ns"] = time.perf_counter_ns() + 10**11
                task["limit_ns"] = task["benchmark_limit_ns"] = 2**62
            self.grant["allocation_sha256"] = link.allocation(self.plan, task)
            proof, _ = self.run_cpu()
            with self.assertRaisesRegex(ValueError, "different service clock|overlapping"):
                link.verify(self.plan, task, proof)
