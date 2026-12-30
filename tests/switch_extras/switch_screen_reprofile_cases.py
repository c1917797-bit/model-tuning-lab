"""Private in-process synthetic captures and lease clocks. No device or model."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_screen_entry_cases as entry
    import switch_screen_budget as costs
    import switch_screen_prefix as prefix
    import switch_screen_reprofile as gate
    from switch_trial import digest

joint = entry.joint


def child(lease, receipt, duration=10**9):
    return dict(
        lease_sha256=digest(["extra", lease["lease_sha256"]]),
        release_sha256=digest(["restore", lease["lease_sha256"]]),
        hardware_sha256=lease["hardware_sha256"],
        clock_sha256=lease["clock_sha256"],
        devices=4,
        start_ns=lease["end_ns"],
        end_ns=lease["end_ns"] + duration,
        request_sha256=receipt["request_sha256"],
        after_profile_sha256=receipt["after_profile_sha256"],
        reprofile_phase=receipt["reprofile_phase"],
    )


class ReprofileGuards(unittest.TestCase):
    def test_paid_baseline_and_failed_attempts_preserve_only_one_formal_validation(self):
        # 310 ns before a 20 ns native capture. The screen costs max(50,60)
        # and a failed 30 ns child is additional. No idle gap is billable.
        case = dict(
            price=dict(card_seconds=310e-9, remaining_card_ns=310, reprofile_s=15e-9),
            screen_allocation_sha256=digest("header"),
            rewrite_reserves_sha256=digest("quotes"),
        )
        lease = dict(
            start_ns=20,
            end_ns=70,
            devices=1,
            reprofile_failures=[dict(start_ns=80, end_ns=110, devices=1, review={})],
        )
        items = {
            key: dict(
                candidate=key, card_seconds=cost / 10**9, rewrite_reserve=dict(total_ns=terminal)
            )
            for key, cost, terminal in (("paid", 60, 120), ("next", 80, 115), ("last", 95, 25))
        }
        row = dict(candidate="paid", hard_failures=[], screen_usage=dict(charged_ns=60))
        request = dict(treatment=dict(tp=1, pp=1, dp=1))
        for short in (0, 1):
            state = prefix._summary(dict(limit_ns=290 - short), [lease], [], 0, [60])
            budget = costs.Budget(case, items, [row], settlement=state)
            self.assertEqual((budget.paid, budget.left), (90, 200 - short))
            first, last = items["next"], items["last"]
            self.assertTrue(budget.fits(first))
            self.assertEqual(budget.fits(first, last), not short)
            self.assertFalse(budget.fits(last, first))
            decision = dict(
                action="screen",
                screen_budget=budget.summary(),
                rewrite_validation=dict(
                    available_ns=budget.left - budget.screen(first), total_ns=budget.terminal(first)
                ),
            )
            updated = dict(observations=[row], decision=decision)
            result = gate.admission(case, request, updated, Mock())
            self.assertEqual((result["extra_ns"], result["free_ns"]), (5, 5 - short))
            self.assertEqual(result["reason"], "insufficient_reprofile_budget" if short else None)

    def test_strict_child_binding_and_uniqueness(self):
        lease = dict(
            lease_sha256=digest("lease"),
            release_sha256=digest("release"),
            end_ns=200,
            hardware_sha256=digest("hardware"),
            clock_sha256=digest("clock"),
        )
        row = dict(
            request_sha256=digest("request"), screen_usage={"by_arm": {"treatment": {"cards": 4}}}
        )
        receipt = dict(
            request_sha256=row["request_sha256"],
            after_profile_sha256=digest("trace"),
            reprofile_phase="decode",
        )
        self.assertIsNone(gate.verify(lease, row, set()))
        with self.assertRaisesRegex(ValueError, "missing reprofile"):
            gate.verify(lease, row, set(), receipt)
        record = child(lease, receipt)
        lease["reprofile"] = record
        seen = set()
        self.assertEqual(gate.verify(lease, row, seen, receipt), record)
        self.assertEqual(
            seen, {record[k] for k in ("lease_sha256", "release_sha256", "after_profile_sha256")}
        )
        with self.assertRaises(ValueError):
            gate.verify(lease, row, seen)
        for key, value in (
            ("clock_sha256", digest("other")),
            ("hardware_sha256", digest("other")),
            ("devices", 3),
            ("devices", True),
            ("start_ns", 199),
            ("end_ns", 200),
            ("lease_sha256", lease["release_sha256"]),
            ("release_sha256", record["lease_sha256"]),
            ("request_sha256", digest("other")),
            ("after_profile_sha256", digest("other")),
            ("reprofile_phase", "prefill"),
            ("unknown", "extra"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.verify(
                    dict(lease, reprofile=dict(record, **{key: value})), row, set(), receipt
                )

    def test_one_ns_boundary_preserves_next_screen_and_terminal(self):
        request = dict(treatment=dict(tp=2, pp=1, dp=2))
        case = dict(price=dict(reprofile_s=1.0000000001))
        quote = 4_000_000_001
        for action in ("screen", "screening_pass"):
            for extra in (0, 1, quote):
                state = dict(actual_ns=[10**12, 100], charged_ns=[10**12, 100 + quote - extra])
                budget = dict(overrun_ns=0, remaining_ns=10**13, settlement=state)
                terminal = dict(available_ns=50 + extra, total_ns=50)
                result = dict(
                    observations=[dict(hard_failures=[])],
                    decision=dict(action=action, screen_budget=budget, rewrite_validation=terminal),
                )
                ok = gate.admission(case, request, result, Mock())
                self.assertEqual(
                    (ok["reason"], ok["quote_ns"], ok["extra_ns"]), (None, quote, extra)
                )
                terminal["available_ns"] -= 1
                self.assertEqual(
                    gate.admission(case, request, result, Mock())["reason"],
                    "insufficient_reprofile_budget",
                )

    def test_extension_cannot_rewrite_closed_history(self):
        prior = dict(
            header={"schema": "fixture"}, leases=[dict(step=0), dict(step=1)], screen_failures=[]
        )
        pin = digest(prior)
        new = deepcopy(prior)
        new["leases"][-1]["reprofile"] = {"test": 1}
        self.assertEqual(gate.extension((new, digest(new)), pin)[0], new)
        for path in ("older", "last", "header", "failure"):
            drift = deepcopy(new)
            if path == "older":
                drift["leases"][0]["reprofile"] = {}
            elif path == "last":
                drift["leases"][-1]["step"] = 3
            elif path == "header":
                drift["header"]["schema"] = "other"
            else:
                drift["screen_failures"].append({})
            with self.subTest(path=path), self.assertRaises(ValueError):
                gate.extension((drift, digest(drift)), pin)


class FundedTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        entry.Entry.setUpClass()
        cls.addClassCleanup(entry.Entry.doClassCleanups)

    def setUp(self):
        unit = self.unit = entry.Entry()
        unit.setUp()
        self.addCleanup(unit.doCleanups)
        f = self.f = unit.f
        f.case["price"]["reprofile_s"] = 1
        self.before = f.root / "base"
        f.profile = joint.switch_reprofile.collect(
            self.before,
            run_id="before",
            identity_sha256=f.policy["runtime_sha256"],
            treatment_sha256=digest(f.case["baseline"]),
            expected_ranks=4,
            step=self.step,
            capture=self.capture,
            warmup=1,
            prefill=1,
            decode=2,
        )["profile"]
        # Loose fixture limits make the comparison insensitive to thread scheduling.
        f.policy.update(
            profile_sha256=f.profile["evidence_sha256"],
            ttft_ratio=1e9,
            tpot_ratio=1e9,
            throughput_ratio=1e-9,
        )
        self.actual = 4 * 10**13
        self.events = []

    def step(self, run, phase, index):
        return [
            dict(
                run_id=run,
                phase=phase,
                rank=r,
                device=0,
                step=index,
                tokens=16,
                start_ns=start,
                end_ns=start + 10000,
            )
            for r in range(4)
            for start in [r * 100000 + index * 10000]
        ]

    @contextmanager
    def capture(self, raw, run, count):
        yield
        for r in range(count):
            directory = raw / f"rank-{r}"
            directory.mkdir()
            rows = ["Device,Name,Type,Start(ns),End(ns),synthetic"]
            task = "AllReduce,HCCL" if run == "before" else "MatMul,AI_CORE"
            for i in range(1, 4):
                start = r * 100000 + i * 10000
                rows.append(f"0,{task},{start},{start + 8000},true")
            (directory / "kernel_details.csv").write_text("\n".join(rows), encoding="ascii")

    @contextmanager
    def activation(self, cfg):
        self.events.append("activated")
        proof = dict(treatment_sha256=digest(cfg), identity_sha256=self.f.policy["runtime_sha256"])
        try:
            yield proof
        finally:
            proof["released"] = True
            self.events.append("released")

    def close(self, request, receipt):
        source = deepcopy(self.unit.allocation)
        header = source["header"]
        marks = []
        for sample, ranks in joint.evidence.separation.identities(receipt):
            start = len(marks) * 10**11
            marks.append(
                dict(
                    sample_sha256=sample,
                    ranks_sha256=digest(ranks),
                    start_ns=start,
                    end_ns=start + 10**11,
                )
            )
        source["leases"].append(
            dict(
                step=request["step"],
                devices=4,
                lease_sha256=digest("reserved"),
                release_sha256=digest("released"),
                start_ns=0,
                end_ns=self.actual // 4,
                hardware_sha256=header["hardware_sha256"],
                clock_sha256=header["clock_sha256"],
                activations=marks,
            )
        )
        self.closed = source
        self.events.append("screen settled")
        return source, digest(source)

    def trial(self, name, settle):
        f = self.f
        f.policy["case_sha256"] = digest(f.case)
        return joint.trial(
            f.case,
            f.policy,
            f.profile,
            self.before,
            f.root / name,
            history=[],
            references=f.ref,
            activate=self.unit.activate,
            stream=self.unit.stream,
            profile_step=self.step,
            profile_capture=self.capture,
            profile_activation=self.activation,
            run_id="after",
            settle_screen=self.close,
            settle_reprofile=settle,
            **self.unit.inputs(),
        )

    def test_protect_terminal_no_free_reprofile_even_with_positive_quote(self):
        costs = {row["total_ns"] for row in self.unit.book["quotes"].values()}
        self.assertEqual(len(costs), 1)
        self.actual = 10**15 - costs.pop()
        callback = Mock()
        result = self.trial("preserved", callback)
        self.assertEqual(result["decision"]["action"], "screening_pass")
        self.assertEqual(result["reprofile"]["reason"], "insufficient_reprofile_budget")
        self.assertLess(result["reprofile"]["free_ns"], 4)
        self.assertEqual(self.events, ["screen settled"])
        self.assertTrue((self.f.root / "preserved" / "decision.json").is_file())
        callback.assert_not_called()

    def test_skip_when_no_price_or_no_settler(self):
        self.assertEqual(
            self.trial("no-settler", None)["reprofile"]["reason"], "missing_reprofile_settlement"
        )
        del self.f.case["price"]["reprofile_s"]
        self.assertEqual(
            self.trial("no-quote", Mock())["reprofile"]["reason"], "missing_reprofile_quote"
        )
        self.assertEqual(self.events, ["screen settled"] * 2)

    def test_paired_receipt_survives_failed_settlement_without_a_decision(self):
        with self.assertRaisesRegex(ValueError, "reprofile settlement"):
            self.trial("unsettled", lambda *_: (self.closed, digest(self.closed)))
        folder = self.f.root / "unsettled"
        self.assertEqual(self.events, ["screen settled", "activated", "released"])
        for name in ("stream", "paired"):
            self.assertTrue((folder / (name + ".json")).is_file())
        for name in ("decision", "next-preview"):
            self.assertFalse((folder / (name + ".json")).exists())

    def test_replan_from_released_activation_and_both_charges(self):
        import switch_rewrite_task_cases as suite

        settled = {}

        def settle(request, receipt):
            self.events.append("profile settled")
            source = deepcopy(self.closed)
            parent = source["leases"][-1]
            parent["reprofile"] = child(parent, receipt, 2 * 10**9)
            for key in ("start_ns", "end_ns"):
                parent["reprofile"][key] += 123  # a gap without leased cards
            settled.update(source)
            # The callback must not change the retained receipts or request.
            request.clear()
            receipt.clear()
            return source, digest(source)

        result = self.trial("paid", settle)
        self.assertEqual(
            self.events, ["screen settled", "activated", "released", "profile settled"]
        )
        self.assertEqual(result["comparison"]["status"], "compared")
        self.assertTrue(result["comparison"]["synthetic"])
        saved = joint.load(self.f.root / "paid" / "decision.json")
        self.assertEqual(saved["decision"], result["decision"])
        remaining = 10**15 - self.actual - 8 * 10**9
        self.assertEqual(saved["decision"]["screen_budget"]["remaining_ns"], remaining)
        self.assertEqual(saved["decision"]["rewrite_validation"]["available_ns"], remaining)
        # Hand the actual CLI-compatible decision, both closed leases and the
        # original plan to the fixed-batch ledger. The task has two distinct
        # occupied intervals, not a single continuous lease.
        header = settled["header"]
        winner = saved["decision"]["rewrite_validation"]["plan_sha256"]
        checked = next(e for e in self.unit.book["entries"] if digest(e["plan"]) == winner)
        ledger = dict(
            schema="switch-screen-leases/v1",
            clock_sha256=header["clock_sha256"],
            plan_sha256=winner,
            decision_sha256=digest(saved),
            leases=settled["leases"],
        )
        args = dict(**checked, decision=saved, screen_ledger=ledger, limit_ns=remaining)
        manifest = suite.register(args, header["limit_ns"])
        for key in ("allocation_sha256", "clock_sha256"):
            manifest[key] = header[key]
        with self.assertRaisesRegex(ValueError, "omitted"):
            suite.run(args, manifest)
        extra = settled["leases"][0]["reprofile"]
        fields = manifest["leases"][0].keys() - {"purpose"}
        manifest["leases"].append(dict(purpose="screen", **{k: extra[k] for k in fields}))
        bill = suite.run(args, manifest)
        self.assertEqual(bill["task"]["lease_count"], 2)
        self.assertEqual(bill["task"]["actual_ns"], self.actual + 8 * 10**9)
        self.assertEqual(bill["task"]["additional_screen_ns"], 0)
        self.assertEqual(bill["task"]["available_for_benchmark_ns"], remaining)


if __name__ == "__main__":
    unittest.main()
