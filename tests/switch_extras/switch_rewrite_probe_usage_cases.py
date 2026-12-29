"""Interrupt real collector boundaries and audit charges with artificial clocks only."""

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from switch_rewrite_msprof_cases import (
    build,
    checked_entries,
    digest,
    joint,
    link,
    make_case,
    probe,
    traced_fixture,
)

usage = probe.usage
CLOCK = digest("local profile clock")


def closed(req, events, **kwargs):
    started = [e for e in events if e["kind"] == "begin"]
    lease = dict(
        lease_sha256=digest("lease"),
        release_sha256=digest("resource receipt"),
        hardware_sha256=req["plan"]["arms"]["new_native"]["hardware_sha256"],
        clock_sha256=CLOCK,
        devices=6,
        start_ns=1,
        end_ns=10**14,
        released=True,
        samples=[e["sample_sha256"] for e in started],
    )
    lease.update(kwargs)
    return dict(
        schema=usage.BILL, journal_sha256=digest(events), clock_sha256=CLOCK, leases=[lease]
    )


def rechain(events):
    for i, event in enumerate(events):
        if i:
            event["prior_sha256"] = digest(events[i - 1])
    return events


class ProfileUsage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.plan, cls.receipts = traced_fixture(checked_entries(cls.root)[0]["plan"])
        cls.bundle = build(cls.root, cls.plan, cls.receipts)
        cls.req = cls.bundle["request"]
        cls.rows = cls.bundle["records"]

    def setUp(self):
        run = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(run.cleanup)
        self.directory = Path(run.name)
        self.starts = []

    def attempt(self, fail=None, *, target=1, req=None):
        req = req or self.req
        audit = link.Replay(req, self.root)
        slots = iter(enumerate(self.rows))
        stamps = [r[k] for r in self.rows for k in ("started_ns", "released_ns")] + [10**11]
        by_sample = {r["arm"]["sample_sha256"]: r for r in self.rows}

        @contextmanager
        def enter(name, spec, sample):
            self.starts.append(sample)
            self.assertEqual(usage.read(self.directory)[-1]["kind"], "begin")
            current = by_sample[sample]["arm"]
            at = len(self.starts) - 1
            if at == target and fail == "activation":
                raise OSError("private engine error")
            active = dict(
                current,
                released=False,
                prefix_cache=False,
                add_special_tokens=False,
                apply_chat_template=False,
            )
            try:
                yield active, None
            finally:
                if at == target and fail == "release":
                    raise RuntimeError("private engine error")
                active["released"] = True

        def arm(plan, name, groups, raw, activate, seen, timeout, *, purpose):
            i, row = next(slots)
            self.assertEqual(purpose, "msprof")
            value = row["arm"]
            with activate(name, plan["arms"][name], value["sample_sha256"]):
                if i == target and fail == "stream":
                    raise TimeoutError("private engine error")
                if i == target and fail == "interrupt":
                    raise KeyboardInterrupt
            return value

        def export(sample, activation):
            if sample == self.rows[target]["arm"]["sample_sha256"]:
                if fail == "export":
                    raise RuntimeError("private engine error")
                if fail == "audit":
                    return {}
            return by_sample[sample]["export"]

        with (
            usage.journal(self.directory, audit.pin, CLOCK) as log,
            patch.object(probe, "time") as timer,
            patch.object(probe.capture, "_arm", side_effect=arm),
        ):
            timer.perf_counter_ns.side_effect = stamps
            return probe._run(audit, enter, export, {}, 120, log=log)

    def verify_fault(self, fault, target=1):
        error = KeyboardInterrupt if fault == "interrupt" else ValueError
        with self.assertRaises(error) as failure:
            self.attempt(fault, target=target)
        self.assertNotIn("private engine error", str(failure.exception))
        events = usage.read(self.directory)
        self.assertNotIn("private engine error", json.dumps(events))
        self.assertNotIn("prompt_sha256", json.dumps(events))
        data = usage.verify(self.req, events)
        self.assertEqual((data["attempts"], data["accepted"]), (target + 1, target))
        self.assertFalse(data["lease_verified"] or data["retry_authorized"])
        self.assertIsNone(data["remaining_ns"])
        return events, data

    def test_post_release_export_failure_keeps_the_failed_arm_and_seals_directory(self):
        events, data = self.verify_fault("export")
        self.assertEqual(data["status"], "export")
        self.assertFalse(data["missing_release"])
        self.assertEqual(data["charged_floor_ns"], sum(self.req["schedule"][0]["card_ns"].values()))
        self.assertGreater(events[-1]["observed_ns"], events[-2]["released_ns"] - 1)
        with self.assertRaises(FileExistsError):
            self.attempt()
        self.assertEqual(len(self.starts), 2)
        self.assertEqual(events, usage.read(self.directory))
        with self.assertRaisesRegex(ValueError, "stopped journal"):
            usage.verify(self.req, events, records=self.rows)

    def test_first_activation_never_acquired_a_proof(self):
        events, data = self.verify_fault("activation", 0)
        self.assertEqual(data["status"], "activation")
        self.assertTrue(data["missing_release"])
        self.assertEqual(data["charged_floor_ns"], self.req["schedule"][0]["card_ns"]["new_native"])
        self.assertEqual([x["kind"] for x in events], ["header", "begin", "stop"])
        self.assertEqual(usage.verify(self.req, events[:-1])["status"], "interrupted")

    def test_real_arm_aborts_before_first_group_and_records_post_drain(self):
        # Exercise the actual _arm and _group rather than replacing capture.
        @contextmanager
        def broken(name, spec, sample):
            proof = dict(
                arm_sha256=digest(spec),
                sample_sha256=sample,
                quiescent=True,
                activation_sha256=digest("engine"),
                released=False,
                prefix_cache=False,
                apply_chat_template=False,
                add_special_tokens=False,
                settings_sha256=self.plan["preflight"]["settings_sha256"][name],
                measurement_purpose="msprof",
                read_execution=self.fail,
            )

            def stream(texts, settings, deadline):
                raise TimeoutError("private engine error")

            try:
                yield proof, stream
            finally:
                proof.update(released=True)

        audit = link.Replay(self.req, self.root)
        with usage.journal(self.directory, audit.pin, CLOCK) as log:
            with self.assertRaisesRegex(ValueError, "profile-usage"):
                probe._run(audit, broken, self.fail, probe.workload.corpus(), 1, log=log)
        events = usage.read(self.directory)
        self.assertEqual(
            [x["kind"] for x in events], ["header", "begin", "active", "release", "stop"]
        )
        data = usage.verify(self.req, events)
        self.assertEqual((data["attempts"], data["accepted"], data["status"]), (1, 0, "capture"))
        self.assertNotIn("private engine error", json.dumps(events))

    def test_stream_error_after_verified_drain(self):
        _, data = self.verify_fault("stream")
        self.assertFalse(data["missing_release"])

    def test_interrupt_still_propagates_after_persisting_state(self):
        _, data = self.verify_fault("interrupt")
        self.assertEqual(data["status"], "capture")

    def test_release_failure_requires_later_resource_receipt_including_cleanup(self):
        events, data = self.verify_fault("release")
        self.assertEqual(data["status"], "unconfirmed_release")
        self.assertTrue(data["missing_release"])
        self.assertEqual(events[-2]["kind"], "active")
        with self.assertRaisesRegex(ValueError, "does not cover"):
            usage.verify(
                self.req,
                events,
                ledger=closed(self.req, events, end_ns=events[-1]["observed_ns"] - 1),
            )
        delayed = deepcopy(events)
        delayed[-1]["observed_ns"] += 10**12
        unresolved = usage.verify(self.req, delayed)
        self.assertGreater(unresolved["charged_floor_ns"], 4 * 10**12)
        self.assertIsNone(unresolved["lease_card_ns"])
        final = usage.verify(self.req, events, ledger=closed(self.req, events))
        self.assertEqual(final["lease_card_ns"], 6 * (10**14 - 1))
        self.assertEqual(final["lease_card_ns"], final["charged_floor_ns"])
        self.assertFalse(final["missing_release"] or final["retry_authorized"])

    def test_invalid_export_is_charged_before_replay_mutates_state(self):
        _, data = self.verify_fault("audit")
        self.assertEqual(data["status"], "audit")
        self.assertFalse(data["missing_release"])

    def test_cannot_rewrite_chain_skip_activation_or_close_early(self):
        events, _ = self.verify_fault("audit")
        for fault in ("chain", "clock", "early", "index", "reason", "reuse", "reopen", "accept"):
            rows = deepcopy(events)
            if fault == "chain":
                rows[1]["started_ns"] += 1
            if fault == "clock":
                rows[-2]["released_ns"] = True
            if fault == "early":
                rows[-2]["released_ns"] = rows[-4]["started_ns"]
            if fault == "index":
                rows[-4]["index"] += 1
            if fault == "reason":
                rows[-1]["reason"] = "other"
            if fault == "reuse":
                rows[-3]["activation_sha256"] = rows[1]["sample_sha256"]
            if fault == "reopen":
                rows.append(dict(rows[1]))
            if fault == "accept":
                rows.pop(-2)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                usage.verify(self.req, rows if fault == "chain" else rechain(rows))

    def test_real_reservation_must_cover_each_sample_once_and_only_once(self):
        events, _ = self.verify_fault("export")
        bill = closed(self.req, events)
        row = bill["leases"][0]
        for keys in (
            dict(released=False),
            dict(start_ns=1000),
            dict(end_ns=2000),
            dict(hardware_sha256=digest("elsewhere")),
            dict(devices=3),
            dict(devices=True),
            dict(clock_sha256=digest("elsewhere")),
            dict(lease_sha256=CLOCK),
            dict(samples=row["samples"][:-1]),
            dict(samples=row["samples"][::-1]),
            dict(samples=row["samples"] * 2),
            dict(release_sha256=row["lease_sha256"]),
        ):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                usage.verify(self.req, events, ledger=closed(self.req, events, **keys))
        with self.assertRaises(ValueError):
            usage.verify(self.req, events, ledger=dict(bill, journal_sha256=digest("other")))
        with self.assertRaises(ValueError):
            usage.verify(self.req, events, ledger=dict(bill, leases=[row, row]))

    def test_cli_reconciles_export_failure_without_billing_unleased_export_time(self):
        events, _ = self.verify_fault("export")
        stop = events[-2]["released_ns"]
        events[-1]["observed_ns"] = stop + 10**12
        (self.directory / usage.FILE).write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
        )
        ledger = closed(self.req, events, end_ns=stop)
        for file, value in (("request.json", self.req), ("leases.json", ledger)):
            (self.directory / file).write_text(json.dumps(value), encoding="utf-8")
        output = self.directory / "result.json"
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "rewrite",
                    "profile-usage",
                    str(self.directory / "request.json"),
                    str(self.directory),
                    "--leases",
                    str(self.directory / "leases.json"),
                    "--out",
                    str(output),
                ]
            )
        report = json.loads(output.read_bytes())
        self.assertEqual(report["lease_card_ns"], 6 * (stop - 1))
        self.assertEqual(report["status"], "export")
        self.assertFalse(report["retry_authorized"] or report["performance_evidence"])

    def test_budget_must_be_checked_before_each_activation_in_capture_and_replay(self):
        folder = self.directory / "high"
        folder.mkdir()
        bundle = build(folder, self.plan, self.receipts, lead_ns=10**10)
        req = bundle["request"]
        req["limit_ns"] = req["quoted_ns"]
        with self.assertRaisesRegex(ValueError, "remaining profiling budget"):
            link.replay(bundle, folder)
        self.rows = bundle["records"]
        self.root = folder
        with self.assertRaisesRegex(ValueError, "remaining profiling budget"):
            self.attempt(req=req)
        self.assertEqual(len(self.starts), 1)
        data = usage.verify(req, usage.read(self.directory))
        self.assertEqual(data["status"], "budget")
        self.assertEqual(data["charged_floor_ns"], 4 * (self.rows[0]["released_ns"] - 999))

    def test_full_replay_pins_log_records_and_whole_lease_and_blocks_last_overrun(self):
        bundle, cost = self.attempt()
        self.assertEqual(bundle["journal"], usage.read(self.directory))
        for raw in self.root.glob("kernel_details_*.csv"):
            (self.directory / raw.name).write_bytes(raw.read_bytes())
        report = link.replay(bundle, self.directory)
        self.assertEqual(report["charged_floor_ns"], cost["charged_floor_ns"])
        self.assertFalse(report["lease_verified"])
        events = bundle["journal"]
        bill = closed(self.req, events, end_ns=10**17)
        overrun = link.replay(dict(bundle, leases=bill), self.directory)
        self.assertGreater(overrun["overrun_ns"], 0)
        with self.assertRaisesRegex(ValueError, "overrun"):
            link.diagnosis.planning(make_case(bundle), self.plan, overrun)
        with self.assertRaisesRegex(ValueError, "unsettled"):
            link.diagnosis.planning(make_case(bundle), self.plan, dict(report, synthetic=False))
        wrong = deepcopy(bundle)
        wrong["records"][-1]["released_ns"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            link.replay(wrong, self.directory)
        wrong = deepcopy(bundle)
        wrong["journal"].pop()
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            link.replay(wrong, self.directory)
