"""Synthetic clocks and private-style aggregates. No hardware evidence."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import switch_rewrite_task_cases as tasks

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_task_timeline as timeline
    import task_cost
    from switch_trial import digest


def example_timeline(manifest):
    """Illustrative JSONL rows and an independently pinned mapping for fixture clocks."""
    origin = 1_600_000_000_000_000_000
    leases = manifest["leases"]
    first = leases[0]["start_ns"] if leases else 1000
    last = leases[-1]["end_ns"] if leases else 2000
    skill = digest("fixture task skill")
    events = [
        dict(
            event="start",
            ns=origin + min(first, 100),
            workload=manifest["plan_sha256"],
            skill=skill,
        )
    ]
    for row in leases:
        events.extend(
            [
                dict(event="allocate", ns=origin + row["start_ns"], cards=row["devices"]),
                dict(event="release", ns=origin + row["end_ns"]),
            ]
        )
    events.append(dict(event="not-first-pass", ns=origin + last + 500, evidence=digest(manifest)))
    mapping = dict(
        schema=timeline.SCHEMA,
        manifest_sha256=digest(manifest),
        clock_sha256=manifest["clock_sha256"],
        skill_sha256=skill,
        events_sha256=digest(events),
        calibration_sha256=digest("fixture clock calibration record"),
        max_drift_ppm=0,
        anchors=[dict(task_ns=x, calendar_ns=origin + x, error_ns=0) for x in (0, last + 2000)],
    )
    return events, mapping, digest(mapping)


class Timeline(unittest.TestCase):
    def setUp(self):
        self.manifest = dict(
            schema="switch-rewrite-task/v1",
            clock_sha256=digest("clock"),
            plan_sha256=digest("plan"),
            leases=[
                dict(
                    purpose=purpose,
                    lease_sha256=digest(["lease", a]),
                    release_sha256=digest(["release", a]),
                    devices=n,
                    start_ns=a,
                    end_ns=a + 1000,
                )
                for a, n, purpose in ((1000, 4, "screen"), (4000, 2, "failure"))
            ],
        )
        self.events, self.mapping, self.pin = example_timeline(self.manifest)

    def reseal(self):
        self.mapping["events_sha256"] = digest(self.events)
        return timeline.verify(self.manifest, self.events, self.mapping, digest(self.mapping))

    def test_equal_card_time_different_leases(self):
        original = task_cost.measure(self.events)
        self.events[1]["cards"], self.events[3]["cards"] = 2, 4
        self.assertEqual(original, task_cost.measure(self.events))
        with self.assertRaisesRegex(ValueError, "different cards"):
            self.reseal()
        self.events[1]["cards"], self.events[3]["cards"] = 4, 2
        self.events[1]["ns"] += 1
        self.events[2]["ns"] += 1
        self.assertEqual(original, task_cost.measure(self.events))
        with self.assertRaisesRegex(ValueError, "calendar endpoint"):
            self.reseal()

    def test_one_clock_must_explain_both_durations_and_gap(self):
        for anchor in self.mapping["anchors"]:
            anchor["error_ns"] = 20
        # Every endpoint independently falls in the envelope. Their offsets
        # disagree by one tick despite zero possible drift across the gap.
        self.events[3]["ns"] += 1
        self.events[4]["ns"] += 1
        with self.assertRaisesRegex(ValueError, "drift"):
            self.reseal()
        self.events[1]["ns"] += 1
        self.events[2]["ns"] += 1
        self.assertEqual(self.reseal()["max_endpoint_error_ns"], 21)
        self.events[2]["ns"] += 1
        with self.assertRaisesRegex(ValueError, "drift"):
            self.reseal()

    def test_drift_boundary_and_no_second_charge(self):
        self.mapping["max_drift_ppm"] = 1000
        self.events[4]["ns"] += 1
        self.events.insert(2, dict(event="repeat_runs", ns=self.events[1]["ns"]))
        report = self.reseal()
        self.assertEqual(report["actual_ns"], 6000)
        self.assertEqual(report["calendar_card_ns"], 6002)
        self.assertEqual(report["lease_count"], 2)
        self.assertEqual(report["additional_charge_ns"], 0)
        self.assertIsNone(report["onboarding_hours"])
        self.assertEqual(report["repeat_runs"], 1)
        self.assertEqual(report["first_pass"], 0)
        self.assertEqual(report["elapsed_ns"], 5400)
        self.mapping["max_drift_ppm"] = 999
        with self.assertRaisesRegex(ValueError, "drift"):
            self.reseal()

    def test_external_pins_and_endpoints(self):
        with self.assertRaises(ValueError):
            timeline.verify(self.manifest, self.events, self.mapping, digest("wrong"))
        with self.assertRaises(ValueError):
            timeline.verify(dict(self.manifest, limit_ns=123), self.events, self.mapping, self.pin)
        for k in (
            "calibration_sha256",
            "clock_sha256",
            "events_sha256",
            "manifest_sha256",
            "skill_sha256",
        ):
            m = dict(self.mapping, **{k: "0" * 64})
            with self.subTest(field=k), self.assertRaises(ValueError):
                timeline.verify(self.manifest, self.events, m, digest(m))
        for i, k in ((0, "skill"), (0, "workload"), (-1, "evidence"), (1, "cards"), (2, "ns")):
            original = self.events
            self.events = deepcopy(original)
            self.events[i][k] = True if k in ("cards", "ns") else digest("other")
            with self.subTest(field=k), self.assertRaises(ValueError):
                self.reseal()
            self.events = original
        del self.events[1:3]
        with self.assertRaisesRegex(ValueError, "lease count"):
            self.reseal()

    def test_clock_bracketing_and_monotonicity(self):
        wrong = dict(self.mapping, calibration_sha256=self.mapping["clock_sha256"])
        with self.assertRaisesRegex(ValueError, "independent calibration"):
            timeline.verify(self.manifest, self.events, wrong, digest(wrong))
        with patch.object(timeline.time, "time_ns", return_value=self.events[-1]["ns"]):
            with self.assertRaisesRegex(ValueError, "future calendar"):
                self.reseal()
        for anchor in self.mapping["anchors"]:
            anchor["error_ns"] = 101
        with self.assertRaisesRegex(ValueError, "cover"):
            self.reseal()
        for anchor in self.mapping["anchors"]:
            anchor["error_ns"] = 0
        self.mapping["anchors"][0]["calendar_ns"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.reseal()
        self.mapping["anchors"][0]["calendar_ns"] -= 1
        self.events[1]["ns"] = self.events[2]["ns"] + 1
        with self.assertRaisesRegex(ValueError, "clock reversal"):
            self.reseal()

    def test_no_allocations_and_adjacent_intervals(self):
        m = dict(self.manifest, leases=[])
        checked = timeline.verify(m, *example_timeline(m))
        self.assertEqual(checked["lease_count"], 0)
        self.assertEqual(checked["actual_ns"], 0)
        self.manifest["leases"][1]["start_ns"] = 2000
        self.assertEqual(
            timeline.verify(self.manifest, *example_timeline(self.manifest))["actual_ns"], 10000
        )
        self.manifest["leases"][1]["release_sha256"] = self.manifest["leases"][0]["lease_sha256"]
        with self.assertRaisesRegex(ValueError, "reused"):
            timeline.verify(self.manifest, *example_timeline(self.manifest))


class TimelineReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.entry = tasks.paid.checked_entries(cls.root)[0]
        cls.plan = cls.entry["plan"]
        cls.chain = tasks.paid.receipts(cls.plan)
        cls.limit = tasks.budget.cost.estimate(**cls.entry)["total_ns"]

    def arguments(self, count):
        args = dict(self.entry, limit_ns=self.limit)
        if count:
            args["receipts"] = self.chain[:count]
            args["ledger"] = tasks.closed(tasks.paid.example_ledger(self.plan, args["receipts"]))
        manifest = tasks.register(args, self.limit)
        events, mapping, pin = example_timeline(manifest)
        return (
            dict(args, task_manifest=manifest, task_sha256=digest(manifest)),
            dict(task_journal=events, task_clock=mapping, task_clock_sha256=pin),
        )

    def test_closed_task_history_cannot_be_dropped_or_replaced(self):
        args, audit = self.arguments(0)
        raw = tasks.budget.account(**args)
        self.assertNotIn("task_closed", raw["reasons"])
        closed = tasks.budget.account(**args, **audit)
        self.assertEqual(closed["reasons"], [*raw["reasons"], "task_closed"])
        self.assertFalse(closed["eligible_for_review"])
        self.assertFalse(closed["task"]["task_cost_evidence"])
        self.assertEqual(raw["task"]["charged_ns"], closed["task"]["charged_ns"])
        repeated = tasks.budget.account(**args, **audit, previous_account=closed)
        self.assertEqual(repeated["incremental_paid_ns"], 0)
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "closed task timeline"):
            tasks.budget.collect_next(**args, previous_account=closed, activate=callback)
        callback.assert_not_called()
        changed = deepcopy(audit)
        changed["task_clock"]["calibration_sha256"] = digest("changed proof")
        changed["task_clock_sha256"] = digest(changed["task_clock"])
        with self.assertRaisesRegex(ValueError, "closed task timeline"):
            tasks.budget.account(**args, **changed, previous_account=closed)
        with self.assertRaisesRegex(ValueError, "pinned manifest"):
            tasks.budget.account(**self.entry, limit_ns=self.limit, **audit)
        with self.assertRaisesRegex(ValueError, "pinned clock"):
            tasks.budget.account(**args, task_journal=audit["task_journal"])
        with patch.object(timeline, "verify", return_value=dict(actual_ns=1)):
            with self.assertRaisesRegex(ValueError, "different timeline usage"):
                tasks.budget.account(**args, **audit)

    def test_four_receipts_close_without_second_charge(self):
        args, audit = self.arguments(4)
        bill = tasks.budget.account(**args, **audit)
        allocation = bill["task"]
        self.assertEqual(allocation["actual_ns"], allocation["timeline"]["actual_ns"])
        self.assertEqual(allocation["charged_ns"], bill["paid_ns"])
        self.assertEqual(allocation["timeline"]["lease_count"], 4)
        self.assertNotIn("task_closed", bill["reasons"])
        self.assertFalse(bill["eligible_for_review"])

    def test_budget_and_report_cli_and_duplicate_jsonl(self):
        args, audit = self.arguments(2)

        def put(name, obj):
            file = self.root / name
            file.write_text(json.dumps(obj), encoding="utf-8")
            return str(file)

        plan = put("checked.json", self.plan)
        price = put("price.json", self.entry["price"])
        main, tail = [put(str(i) + ".json", rec) for i, rec in enumerate(args["receipts"])]
        journal = self.root / "task.jsonl"
        journal.write_text(
            "".join(json.dumps(row) + "\n" for row in audit["task_journal"]), encoding="utf-8"
        )
        flags = [
            "--ledger",
            put("ledger.json", args["ledger"]),
            "--limit-ns",
            str(self.limit),
            "--task-manifest",
            put("manifest.json", args["task_manifest"]),
            "--task-sha256",
            args["task_sha256"],
            "--task-journal",
            str(journal),
            "--task-clock",
            put("clock.json", audit["task_clock"]),
            "--task-clock-sha256",
            audit["task_clock_sha256"],
        ]
        out = self.root / "bill.json"
        with redirect_stdout(StringIO()):
            tasks.budget.main(
                [
                    "budget",
                    plan,
                    price,
                    "--receipt",
                    main,
                    "--receipt",
                    tail,
                    *flags,
                    "--out",
                    str(out),
                ]
            )
        bill = json.loads(out.read_bytes())
        self.assertEqual(bill["task"]["timeline"]["mapping_sha256"], audit["task_clock_sha256"])
        report = ["report", plan, main, tail]
        capture = StringIO()
        with redirect_stdout(capture):
            tasks.paid.q.main([*report, "--price", price, *flags])
        summary = json.loads(capture.getvalue())
        self.assertFalse(summary["ready_for_old_best"])
        self.assertIn("task_closed", summary["separation"]["budget_reasons"])
        self.assertEqual(summary["separation"]["task"]["timeline"], bill["task"]["timeline"])
        for flag in ("--task-journal", "--task-clock", "--task-clock-sha256"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "paired accounting"):
                tasks.paid.q.main([*report, flag, "orphan"])
        journal.write_text('{"event":"start","event":"start"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            tasks.paid.q.main([*report, "--price", price, *flags])


if __name__ == "__main__":
    unittest.main()
