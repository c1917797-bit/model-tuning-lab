"""Synthetic clocks for resource accounting. No hardware or external data."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rewrite_metrics_cases as samples

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_usage as usage
    from switch_trial import digest
    import task_cost


def example_ledger(plan, receipts):
    """Illustrative one-lease-per-receipt journal for the deterministic fixture clocks."""
    if plan["scope"] != "fixture":
        raise ValueError("example billing requires fixture provenance")
    clock = digest("example clock")
    spec = plan["arms"]["new_native"]
    leases = []
    for raw in receipts:
        stamps = []
        for batch in raw["batches"]:
            for pair in batch["rounds"]:
                for arm in pair:
                    start = arm["groups"][0]["start_ns"]
                    end = max(r["end_ns"] for r in arm["groups"][-1]["requests"])
                    stamps.append(
                        dict(
                            sample_sha256=arm["sample_sha256"],
                            activation_sha256=arm["activation_sha256"],
                            start_ns=start,
                            ready_ns=start,
                            close_ns=end,
                            end_ns=end,
                        )
                    )
        stamps[0]["start_ns"] -= 10
        stamps[-1]["end_ns"] += 20
        leases.append(
            dict(
                lease_sha256=digest(["example lease", digest(raw)]),
                clock_sha256=clock,
                hardware_sha256=spec["hardware_sha256"],
                devices=spec["devices"],
                start_ns=stamps[0]["start_ns"] - 30,
                end_ns=stamps[-1]["end_ns"] + 40,
                activations=stamps,
            )
        )
    return dict(
        schema="switch-rewrite-ledger/v1",
        plan_sha256=digest(plan),
        receipts_sha256=digest(list(map(digest, receipts))),
        clock_sha256=clock,
        leases=leases,
    )


def _chain(plan):
    head = samples.receipt_for(plan)
    return [
        head,
        samples.receipt_for(plan, section="coverage"),
        samples.receipt_for(plan, control="old_best", prior=head),
        samples.receipt_for(plan, control="old_best", prior=head, section="coverage"),
    ]


def _join(ledger):
    leases = ledger["leases"]
    first, second = leases[:2]
    first["activations"].extend(second["activations"])
    first["end_ns"] = second["end_ns"]
    leases.pop(1)


class LeaseUsage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = samples.sample_plan()
        for arm in cls.plan["arms"].values():
            arm["devices"] = 4
        cls.records = _chain(cls.plan)

    def test_exact_card_nanoseconds_and_incremental_charge(self):
        old = None
        total = 0
        for n in (1, 2, 3, 4):
            records = self.records[:n]
            ledger = example_ledger(self.plan, records)
            result = usage.verify(self.plan, records, ledger, previous=old)
            self.assertEqual(len(result["activations"]), n * 32)
            self.assertEqual(result["unit"], "card_ns")
            for receipt in result["receipts"]:
                self.assertEqual(receipt["warmup_ns"] + receipt["measured_ns"], receipt["card_ns"])
            for activation in result["activations"]:
                self.assertEqual(
                    sum(activation["group_card_ns"]),
                    activation["parts_card_ns"]["warmup"] + activation["parts_card_ns"]["measured"],
                )
            self.assertEqual(result["previous_ns"], total)
            self.assertEqual(result["previous_sha256"], digest(old) if old else None)
            self.assertEqual(result["incremental_ns"], result["receipts"][-1]["card_ns"])
            total += result["incremental_ns"]
            self.assertIs(type(total), int)
            self.assertEqual(total, result["total_ns"])
            for key in ("activations", "receipts", "leases"):
                self.assertEqual(sum(r["card_ns"] for r in result[key]), total)
            self.assertEqual(sum(result["parts_card_ns"].values()), total)
            self.assertEqual(result["parts_card_ns"]["idle"], 4 * 70 * n)
            self.assertEqual(result["parts_card_ns"]["load"], 4 * 10 * n)
            self.assertEqual(result["parts_card_ns"]["release"], 4 * 20 * n)
            self.assertEqual(
                result["parts_card_ns"]["warmup"] * 3, result["parts_card_ns"]["measured"]
            )
            self.assertEqual(result["billed_wall_ns"] * 4, total)
            self.assertFalse(result["task_cost_evidence"] or result["service_evidence"])
            old = ledger
        self.assertEqual(total, 19_440_000_400 * 4)

    def test_task_cost_interval_arithmetic_and_no_wall_clock_claim(self):
        # Reference only. No fabricated task journal is written or returned by the verifier.
        ledger = example_ledger(self.plan, self.records)
        ledger["leases"][1]["devices"] = 8
        events = [dict(event="start", ns=0, workload=digest(self.plan), skill=digest("fixture"))]
        for lease in ledger["leases"]:
            events.extend(
                [
                    dict(event="allocate", ns=lease["start_ns"], cards=lease["devices"]),
                    dict(event="release", ns=lease["end_ns"]),
                ]
            )
        events.append(dict(event="not-first-pass", ns=events[-1]["ns"], evidence=digest(ledger)))
        result = usage.verify(self.plan, self.records, ledger)
        self.assertAlmostEqual(task_cost.measure(events)["npu_seconds"], result["total_ns"] / 1e9)
        self.assertGreater(result["unleased_ns"], result["billed_wall_ns"])
        self.assertEqual(result["parts_card_ns"]["spare"], result["leases"][1]["card_ns"] // 2)
        self.assertNotIn("npu_seconds", result)

    def test_same_lease_across_receipts_includes_idle_gap_and_final_release(self):
        records = self.records[:2]
        ledger = example_ledger(self.plan, records)
        first, second = ledger["leases"]
        gap = second["start_ns"] - first["end_ns"]
        before = usage.verify(self.plan, records, ledger)
        _join(ledger)
        after = usage.verify(self.plan, records, ledger)
        self.assertEqual(before["unleased_ns"], gap)
        self.assertEqual(after["unleased_ns"], 0)
        self.assertEqual(before["total_ns"] + gap * 4, after["total_ns"])
        self.assertEqual(after["parts_card_ns"]["idle"], 4 * (gap + 140))
        self.assertEqual(after["activations"][-1]["bill_until_ns"], second["end_ns"])
        self.assertEqual(
            after["activations"][32]["bill_from_ns"], first["activations"][31]["end_ns"]
        )
        first["end_ns"] = (1 << 62) + 13
        first["devices"] = 5
        exact = usage.verify(self.plan, records, ledger)
        self.assertEqual(exact["total_ns"], 5 * ((1 << 62) + 13 - first["start_ns"]))
        self.assertEqual(exact["parts_card_ns"]["spare"], exact["billed_wall_ns"])

    def test_gap_between_groups_and_multiple_leases_within_receipt(self):
        records = deepcopy(self.records[:1])
        a = records[0]["batches"][0]["rounds"][0][0]
        a["groups"][1]["start_ns"] += 1234
        ledger = example_ledger(self.plan, records)
        lease = ledger["leases"][0]
        split = lease["activations"][10]["start_ns"]
        later = dict(
            lease,
            start_ns=split,
            lease_sha256=digest("second"),
            activations=lease["activations"][10:],
            devices=6,
        )
        lease.update(end_ns=split, activations=lease["activations"][:10])
        ledger["leases"].append(later)
        r = usage.verify(self.plan, records, ledger)
        self.assertEqual(r["parts_card_ns"]["idle"], (70 + 1234) * 4)
        self.assertEqual(r["activations"][0]["group_ns"][1], 5_000_000 * 2 - 1234)
        self.assertEqual(r["activations"][10]["reserved_devices"], 6)
        self.assertEqual(r["activations"][10]["active_devices"], 4)
        # The 16-wide window ends with the slowest request. Summing all latencies overbills.
        last = records[0]["batches"][-1]["rounds"][-1][-1]["groups"][-1]
        self.assertEqual(
            r["activations"][-1]["group_ns"][-1],
            max(x["end_ns"] - last["start_ns"] for x in last["requests"]),
        )

    def test_sealed_history_cannot_be_reopened_or_silently_repriced(self):
        records = self.records[:2]
        sealed = example_ledger(self.plan, records[:1])
        for drift in (
            _join,
            lambda book: book["leases"][0].update(devices=5),
            lambda book: book["leases"][0].update(start_ns=0),
            lambda book: book["leases"][0]["activations"][0].update(start_ns=995),
            lambda book: book["leases"][0].update(lease_sha256=digest("replacement")),
        ):
            ledger = example_ledger(self.plan, records)
            drift(ledger)
            # Each journal in isolation is internally consistent.
            usage.verify(self.plan, records, ledger)
            with self.assertRaisesRegex(ValueError, "closed lease"):
                usage.verify(self.plan, records, ledger, previous=sealed)
        with self.assertRaisesRegex(ValueError, "strict prefix"):
            usage.verify(self.plan, records[:1], sealed, previous=sealed)
        altered = deepcopy(records)
        altered[0]["batches"][0]["rounds"][0][0]["sample_sha256"] = digest("different")
        with self.assertRaisesRegex(ValueError, "strict prefix"):
            usage.verify(self.plan, altered, example_ledger(self.plan, altered), previous=sealed)

    def test_reject_ledger_reuse_missing_proof_and_bad_boundaries(self):
        records = self.records[:2]
        for key in ("clock_sha256", "plan_sha256", "receipts_sha256"):
            ledger = example_ledger(self.plan, records)
            ledger[key] = digest("different")
            with self.assertRaises(ValueError):
                usage.verify(self.plan, records, ledger)
        for name, change in (
            ("clock", lambda a, b, x: x.update(start_ns=True)),
            ("wrong-clock", lambda a, b, x: b.update(clock_sha256=digest("wrong"))),
            ("hardware", lambda a, b, x: b.update(hardware_sha256=digest("wrong"))),
            ("devices", lambda a, b, x: a.update(devices=3)),
            ("boolean", lambda a, b, x: a.update(devices=True)),
            ("reused", lambda a, b, x: b.update(lease_sha256=a["lease_sha256"])),
            ("collision", lambda a, b, x: b.update(lease_sha256=x["sample_sha256"])),
            ("overlap", lambda a, b, x: b.update(start_ns=a["end_ns"] - 1)),
            ("before-rent", lambda a, b, x: a.update(start_ns=x["start_ns"] + 1)),
            ("open", lambda a, b, x: b.pop("end_ns")),
            ("missing", lambda a, b, x: b["activations"].pop()),
            ("extra", lambda a, b, x: b["activations"].append(x)),
            ("reordered", lambda a, b, x: a["activations"].reverse()),
            ("stale", lambda a, b, x: x.update(activation_sha256=digest("wrong"))),
            ("late", lambda a, b, x: x.update(ready_ns=x["ready_ns"] + 1)),
            ("early", lambda a, b, x: x.update(close_ns=x["close_ns"] - 1)),
            ("activation-overlap", lambda a, b, x: x.update(end_ns=x["end_ns"] + 1)),
        ):
            ledger = example_ledger(self.plan, records)
            a, b = ledger["leases"]
            change(a, b, a["activations"][0])
            with self.subTest(name=name), self.assertRaises(ValueError):
                usage.verify(self.plan, records, ledger)

    def test_invalid_prefix_drift_and_cross_receipt_reuse(self):
        for records in (
            [],
            self.records * 2,
            self.records[1:2],
            self.records[2:],
            self.records[:1] * 2,
        ):
            with self.assertRaises(ValueError):
                usage.verify(self.plan, records, {})
        with self.assertRaisesRegex(ValueError, "CPU"):
            usage.verify(dict(self.plan, scope="cpu_diagnostic"), self.records, {})
        for fault in ("duplicate", "gate", "clock"):
            rows = deepcopy(self.records[:3])
            tail = rows[1]["batches"][0]["rounds"][0][0]
            incumbent = rows[2]["batches"][0]["rounds"][0][0]
            if fault == "duplicate":
                incumbent["activation_sha256"] = tail["sample_sha256"]
            elif fault == "gate":
                tail["groups"][0]["requests"][0]["finish"] = "error"
            else:
                incumbent["groups"][0]["start_ns"] = tail["groups"][0]["start_ns"]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                usage.verify(self.plan, rows, example_ledger(self.plan, rows))
