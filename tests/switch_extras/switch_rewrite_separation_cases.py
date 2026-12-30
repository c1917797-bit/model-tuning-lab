"""Audit three purposes with the pinned 357-row input, tiny weights and synthetic times."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import switch_rewrite_budget_cases as paid
import switch_rewrite_msprof_cases as fx
from switch_rewrite_probe_usage_cases import closed
from switch_rewrite_profile_series_cases import BUDGET, save, seal, series, usage

budget, digest, sep = paid.budget, paid.digest, paid.budget.separation


class Separation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = paid.RewriteBudget
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        cls.plan, cls.rows = paid.traced_fixture(base.plan)
        cls.ledger = paid.example_ledger(cls.plan, cls.rows)
        cls.price = paid.example_price(cls.plan)
        cls.root = base.root
        cls.shared = cls.root / "shared"
        cls.shared.mkdir()
        cls.bundle = fx.build(cls.shared, cls.plan, cls.rows)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def screen(self, *, reuse=False):
        trial = paid.RewriteBudget()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        first = trial.replay()["decision"]
        history = []
        if not reuse:
            history.append(trial.f.simulate(first["request"], (1.15, 1.3)))
            first = trial.replay(history)["decision"]
        entry = next(
            e
            for e in trial.entries
            if digest(e["plan"]) == first["rewrite_validation"]["plan_sha256"]
        )
        chain = paid.receipts(entry["plan"])[:1]
        ledger = paid.example_ledger(entry["plan"], chain)
        sample = trial.f.simulate(first["request"])
        if reuse:
            left = sample["cells"][0]["pairs"][0][0]
            left["sample_id"] = ledger["leases"][0]["activations"][0]["sample_sha256"]
            left["rank_proofs"]["0"] = ledger["leases"][0]["lease_sha256"]
        result = trial.replay([*history, sample])
        self.assertEqual(result["decision"]["action"], "screening_pass")
        return (
            dict(
                **entry,
                decision=result,
                limit_ns=result["decision"]["screen_budget"]["remaining_ns"],
            ),
            chain,
            ledger,
        )

    def test_paid_screen_cannot_buy_its_own_primary_receipt(self):
        kw, rows, ledger = self.screen(reuse=True)
        with self.assertRaisesRegex(ValueError, "screen reuses"):
            budget.account(**kw, receipts=rows, ledger=ledger)

    def test_prior_unsuccessful_screen_proof_remains_reserved_for_failures(self):
        kw, _, _ = self.screen()
        result = kw["decision"]
        self.assertEqual(len(result["screen_proofs"]), 2)
        self.assertEqual(
            budget.account(**kw)["separation"]["screen_proofs"], len(result["verified_ids"])
        )
        failed = paid.example_failures(kw["plan"], [], None)
        first = result["screen_proofs"][0][0][1]["0"]
        failed["attempts"][0]["leases"][0]["samples"][0]["sample_sha256"] = first
        with self.assertRaisesRegex(ValueError, "screen reuses"):
            budget.account(**kw, failures=failed)
        before = result["verified_ids"].pop()
        with self.assertRaisesRegex(ValueError, "changed verified"):
            sep.screen(result)
        result["verified_ids"].append(before)
        for edit, why in (
            ("truncate", "incomplete screen activations"),
            ("rank", "missing screen ranks"),
            ("identity", "different screen proof"),
        ):
            changed = deepcopy(result)
            batch = changed["screen_proofs"][0]
            if edit == "truncate":
                del batch[2:]
            elif edit == "rank":
                batch[0][1]["unknown"] = batch[0][1].pop("0")
            else:
                batch[0][0] = digest("new sample")
            changed["observations"][0]["evidence"] = digest(batch)
            with self.assertRaisesRegex(ValueError, why):
                sep.screen(changed)
        result["screen_proofs"][0][0][1]["0"] = digest("amended")
        with self.assertRaisesRegex(ValueError, "different screen"):
            sep.screen(result)

    def params(self, root, pin):
        return dict(
            price=self.price,
            limit_ns=10**17,
            ledger=self.ledger,
            diagnostic=root,
            diagnostic_sha256=pin,
        )

    def test_purpose_change_alone_does_not_make_an_independent_profile(self):
        kw = self.params(self.shared, digest(self.bundle))
        with self.assertRaisesRegex(ValueError, "execution proof reused"):
            budget.account(self.plan, **kw, receipts=self.rows)
        with self.assertRaisesRegex(ValueError, "different diagnostic bundle"):
            budget.account(
                self.plan, **dict(kw, diagnostic_sha256=digest("another")), receipts=self.rows
            )
        a, b = sep.Executions(), sep.Executions()
        arm = self.bundle["records"][0]["arm"]
        a.arm(arm)
        edited = deepcopy(arm)
        edited.update(sample_nonce=digest("other nonce"), activation_sha256=digest("other proof"))
        edited["sample_sha256"] = fx.link.metrics.sample_id(
            edited["arm_sha256"], "msprof", edited["sample_nonce"]
        )
        for g in edited["groups"]:
            g["execution"].update(
                activation_sha256=edited["activation_sha256"], sample_sha256=edited["sample_sha256"]
            )
        b.arm(edited)
        with self.assertRaisesRegex(ValueError, "worker group"):
            a.compare(b)

    def test_distinct_complete_profile_and_four_widths_in_report_cli(self):
        independent = fx.build(self.folder, self.plan, self.rows)
        for i, record in enumerate(independent["records"]):
            arm = record["arm"]
            arm["sample_nonce"] = digest(["separate", i])
            sample = fx.link.metrics.sample_id(arm["arm_sha256"], "msprof", arm["sample_nonce"])
            arm["sample_sha256"] = record["export"]["sample_sha256"] = sample
            for g in arm["groups"]:
                g["execution"]["sample_sha256"] = sample
        save(self.folder / fx.probe.MANIFEST, independent)

        def put(name, value):
            save(self.folder / name, value)
            return str(self.folder / name)

        args = [
            "report",
            put("plan", self.plan),
            put("main", self.rows[0]),
            put("tail", self.rows[1]),
            "--ledger",
            put("ledger", self.ledger),
            "--price",
            put("price", self.price),
            "--limit-ns",
            str(10**17),
            "--diagnostic",
            str(self.folder),
            "--diagnostic-sha256",
            digest(independent),
        ]
        out = StringIO()
        with redirect_stdout(out):
            paid.q.main(args)
        result = json.loads(out.getvalue())
        self.assertEqual(result["rows_per_width"], 357)
        self.assertEqual(result["fixed_batches"], [1, 5, 8, 16])
        self.assertTrue(result["separation"]["compared_execution_groups"])
        self.assertFalse(result["separation"]["compared_lease_windows"])
        self.assertFalse(result["ready_for_old_best"])
        self.assertNotIn(independent["records"][0]["arm"]["sample_nonce"], out.getvalue())
        with self.assertRaisesRegex(ValueError, "requires price"):
            paid.q.main(args[:4] + args[-4:])

    def test_profile_cannot_train_on_repeated_rank_proof(self):
        trial = fx.Decisions()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        trial.case = fx.make_case(self.bundle)
        trial.profile = fx.link.profile(trial.case, self.shared)
        replay = fx.link.replay(self.bundle, self.shared)
        direct = fx.diagnosis.planning(trial.case, self.plan, replay)
        self.assertEqual(direct["execution_fingerprints"], trial.profile["execution_fingerprints"])
        self.assertNotIn(self.bundle["records"][0]["arm"]["sample_nonce"], json.dumps(direct))
        trial.space = fx.joint.switch_space.enumerate_space(trial.case)
        trial.ref = [
            [
                dict(id=j, prompt_sha256=digest(["independent", j]), answer_sha256=digest([1, 2]))
                for j in range(16)
            ]
        ]
        trial.policy = dict(
            fx.joint.defaults(trial.case, trial.profile),
            output_mode="natural",
            references=[digest(trial.ref[0])],
        )
        step = trial.plan()["decision"]
        sample = trial.simulate(step["request"], (0.5,))
        sample["cells"][0]["pairs"][0][0]["rank_proofs"]["0"] = self.bundle["records"][-1]["arm"][
            "activation_sha256"
        ]
        with self.assertRaisesRegex(ValueError, "screen reuses profiling"):
            trial.plan([sample])

    def test_matrix_keeps_distinct_candidate_runs_and_tail_reasons(self):
        # Isolated presentation test with made-up aggregate values. No engine replay.
        def pair(control, ms):
            batches = []
            tails = []
            for width in (1, 5, 8, 16):
                stats = dict(median=dict(ttft_p95_ms=ms), max_over_min={}, peak_bytes=[10])
                batches.append(
                    dict(
                        batch=width,
                        reasons=[],
                        arms={control: stats, "new_optimized": stats},
                        same_tokenizer=False,
                        pooled=dict(tokens_per_s=None, requests_per_s=dict(pooled_ratio=1 / ms)),
                        pooled_latency=dict(tpot_p95_ms=None, ttft_p95_ms=dict(treatment=ms + 1)),
                        candidate_over_control=dict(tokens_per_s=None),
                    )
                )
                tails.append(dict(batch=width, padding=-37 % width, reasons=["tail-only"]))
            return (
                dict(
                    control=control,
                    batches=batches,
                    diagnostic_only=False,
                    rank_steps_checked=True,
                    receipt_sha256=digest(control),
                ),
                dict(control=control, batches=tails, main_sha256=digest(control)),
            )

        first = pair("new_native", 2)
        second = pair("old_best", 3)
        rows = paid.q._matrix(first, second)
        self.assertEqual([r["padding"] for r in rows], [0, 3, 3, 11])
        for row in rows:
            for name, ms in (("new_native", 2), ("old_best", 3)):
                self.assertEqual(row[name]["arms"]["new_optimized"]["median"]["ttft_p95_ms"], ms)
                self.assertEqual(row[name]["tail_reasons"], ["tail-only"])
                self.assertIsNone(row[name]["candidate_over_control"]["tokens_per_s"])
                self.assertIsNone(row[name]["pooled"]["tokens_per_s"])
                self.assertEqual(row[name]["pooled"]["requests_per_s"]["pooled_ratio"], 1 / ms)
                self.assertIsNone(row[name]["pooled_latency"]["tpot_p95_ms"])
                self.assertEqual(row[name]["pooled_latency"]["ttft_p95_ms"]["treatment"], ms + 1)
        second[1]["main_sha256"] = first[0]["receipt_sha256"]
        with self.assertRaisesRegex(ValueError, "mismatched matrix"):
            paid.q._matrix(first, second)

    def failed_pass(self, start=10, *, sample=None, clock=None):
        root = self.folder / "pass1"
        root.mkdir()
        req = dict(
            self.bundle["request"],
            budget_sha256=BUDGET,
            folder_sha256=series.directory_id(self.folder),
        )
        save(self.folder / "probe.json", req)
        clock = clock or self.ledger["clock_sha256"]
        prior = series.before(req, root, clock)
        with usage.journal(root, prior.request, clock, history=prior) as log:
            log.write(
                "begin",
                index=0,
                started_ns=start,
                sample_sha256=sample or digest("failed profiling activation"),
            )
            log.write("stop", reason="activation", observed_ns=start + 10)
        events = usage.read(root)
        bill = closed(req, events, start_ns=start - 1, end_ns=start + 20, clock_sha256=clock)
        bill["clock_sha256"] = clock
        review = seal(root, req, events, bill, start + 50)
        return self.params(root, review["attempt_sha256"])

    def test_failed_probe_cannot_hide_behind_purpose_bound_hash(self):
        kw = self.failed_pass(sample=self.bundle["records"][0]["arm"]["sample_sha256"])
        with self.assertRaisesRegex(ValueError, "execution proof reused"):
            budget.account(self.plan, **kw, receipts=self.rows)

    def test_overlap_even_with_different_proofs(self):
        kw = self.failed_pass(start=self.ledger["leases"][0]["start_ns"] + 1)
        with self.assertRaisesRegex(ValueError, "overlapping cross-purpose"):
            budget.account(self.plan, **kw, receipts=self.rows)

    def test_adjacent_leases_allowed_but_missing_history_and_shared_release_rejected(self):
        kw = self.failed_pass(start=self.ledger["leases"][0]["start_ns"] - 20)
        account = budget.account(self.plan, **kw, receipts=self.rows)
        self.assertEqual(account["separation"]["diagnostic_kind"], "failed")
        self.assertEqual(account["separation"]["profile_leases"], 1)
        self.assertTrue(account["separation"]["compared_lease_windows"])
        with self.assertRaisesRegex(ValueError, "different previous diagnostic"):
            budget.account(
                self.plan,
                self.price,
                10**17,
                receipts=self.rows,
                ledger=self.ledger,
                previous_account=account,
            )
        kw["ledger"] = deepcopy(self.ledger)
        kw["ledger"]["leases"][0]["release_sha256"] = digest("resource receipt")
        with self.assertRaisesRegex(ValueError, "execution proof reused"):
            budget.account(self.plan, **kw, receipts=self.rows)

    def test_same_machine_different_clocks_are_not_comparable(self):
        kw = self.failed_pass(clock=digest("unrelated time base"))
        with self.assertRaisesRegex(ValueError, "unverified cross-purpose lease clock"):
            budget.account(self.plan, **kw, receipts=self.rows)
