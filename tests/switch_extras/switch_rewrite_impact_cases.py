"""Paired offline screens on real query_rewrite rows with synthetic clocks and answers."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import product
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_history_cases as fx
import switch_screen_prefix_cases as paid_prefix
from switch_rewrite_cutoff_cases import DAY, dated

with patch.object(sys, "path", [str(fx.paid.ROOT / "scripts"), *sys.path]):
    import switch_rewrite_impact as impact
    import switch_rewrite_shadow  # noqa: F401

budget, digest, joint = fx.budget, fx.digest, fx.paid.joint


def separate(record):
    # A previous synthetic review. Its receipt, lease, group and task IDs are
    # distinct from all the later originals that the outcome verifier replays.
    old = deepcopy(record)
    old["clock_sha256"] = digest("prior independent clock")
    for k in ("account_sha256", "report_sha256", "task_sha256"):
        old[k] = digest(["earlier", old[k]])
    for k in ("receipts", "groups", "proofs"):
        old[k] = [digest(["earlier", v]) for v in old[k]]
    old["batches"][-1]["ratios"]["requests_per_s"] = 0.9
    return dated(old)


def retained(record, day=DAY):
    expected = dated(record, observed=day, reviewed=day)
    expected["review"]["disposition"] = "retain"
    expected["review_sha256"] = digest(expected["review"])
    return expected


class DatedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.plan, chain, bill = fx.build(temp.name, regression=False)
        _, cls.clean = fx.history.observe(
            cls.plan, *chain[2:], prior=chain[0], prior_coverage=chain[1], accounting=bill
        )
        cls.label = dict(receipts=chain, accounting=bill, expected=retained(cls.clean))
        cls.prior = separate(cls.clean)
        cls.entries = [fx.priced(cls.plan), fx.priced(fx.variant(cls.plan, chunk=3072))]
        cls.book = budget.book(cls.entries, reviews=[cls.prior], before=DAY)

    def setUp(self):
        self.runner = fx.RewriteHistory()
        self.runner.plan = self.plan
        self.runner.setUp()
        self.addCleanup(self.runner.doCleanups)
        self.f = self.runner.f

    def day(self, book, before=DAY, receipts=(), **kw):
        audit = {}
        result = self.runner.replay(book, list(receipts), before=before, _review_audit=audit, **kw)
        data = dict(
            before=before,
            case=deepcopy(self.f.case),
            policy=deepcopy(self.f.policy),
            profile=self.f.profile,
            reserves=book,
            receipts=list(receipts),
            options=kw,
            audit_sha256=digest(audit),
        )
        return data, result, audit

    def measure(self, days, labels=()):
        return impact.measure(days, labels, root=self.f.root)

    def test_paired_days_no_false_savings_with_or_without_followup(self):
        hidden = budget.book(self.entries, reviews=[self.prior], before="2024-02-29")
        early, _, first = self.day(hidden, before="2024-02-29")
        late, actual, second = self.day(self.book)
        self.assertFalse(first["diverged"])
        self.assertEqual(second["draws"][0]["change"], "direct_hold")
        self.assertEqual(digest(actual), digest(self.runner.replay(self.book, before=DAY)))
        result = self.measure([early, late])
        self.assertEqual(result["counts"]["unscored"], 1)
        self.assertEqual(result["counts"]["no_direct_hold"], 1)
        self.assertTrue(result["days"][1]["missing_baseline_outcome"])
        labelled = self.measure([early, late], [self.label])
        self.assertEqual(labelled["counts"]["possible_false_hold"], 1)
        self.assertEqual(labelled["days"][1]["baseline_outcome"]["chronology"], "date_only")
        for i in range(2):
            self.assertEqual(result["days"][i]["draws"], labelled["days"][i]["draws"])
        self.assertEqual(labelled["paired_days"], 0)
        self.assertIsNone(labelled["formal_delta_ns"])
        self.assertIsNone(labelled["actual_savings_ns"])
        text = json.dumps(labelled)
        for private in (self.clean["proofs"][0], self.prior["review_sha256"], '"request"'):
            self.assertNotIn(private, text)

    def test_label_must_start_after_history_on_the_same_clock(self):
        manifest = self.label["accounting"]["task_manifest"]
        first = manifest["leases"][0]["start_ns"]
        for offset in (0, 1):
            old = dict(
                self.prior["observation"],
                clock_sha256=manifest["clock_sha256"],
                released_ns=first + offset,
            )
            book = budget.book(self.entries, reviews=[dated(old)], before=DAY)
            day, _, _ = self.day(book)
            if offset:
                with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
                    self.measure([day], [self.label])
            else:
                result = self.measure([day], [self.label])
                verdict = result["days"][0]["baseline_outcome"]
                self.assertEqual(verdict["chronology"], "same_clock_checked")
                self.assertEqual(verdict["status"], "possible_false_hold")
                self.assertNotIn(manifest["clock_sha256"], json.dumps(result))

    def test_later_costs_score_frozen_prices_without_changing_either_decision(self):
        price = fx.paid.example_price(
            self.plan,
            prefill_tps=2640000,
            decode_tps=2640000,
            startup_ns=0,
            release_ns=0,
            group_ns=0,
        )
        entries = [dict(plan=self.plan, price=price)]
        for guarded in (False, True):
            book = budget.book(entries, reviews=[self.prior], before=DAY, reserve_history=guarded)
            day, _, audit = self.day(book)
            before = self.measure([day])
            self.assertEqual(before["reservation_coverage"]["unresolved"], 1)
            self.assertEqual(before["reservation_coverage"]["max_shortfalls"], 1)
            after = self.measure([day], [self.label])
            row = after["days"][0]
            self.assertEqual(row["draws"], audit["draws"])
            self.assertEqual(row["draws"], before["days"][0]["draws"])
            result = row["baseline_outcome"]["reservation"]
            self.assertEqual(result["quoted_ns"], 329329244544)
            self.assertEqual(result["peak_after_sections"], 3)
            self.assertEqual(result["peak_required_ns"], 330062572624)
            self.assertEqual(result["unprotected_gap_ns"], 733328080)
            self.assertEqual(result["observed_gap_ns"], 0 if guarded else 733328080)
            self.assertEqual(after["reservation_coverage"]["min_shortfalls"], int(not guarded))
            self.assertEqual(after["reservation_coverage"]["max_shortfalls"], int(not guarded))
            self.assertIsNone(row["baseline_outcome"]["formal_ns"])
            self.assertIsNone(after["actual_savings_ns"])

    def test_verified_gp_prefix_until_first_divergence_without_decision_drift(self):
        chunks = [128, 256, 512, 1024, 2048, 3072, 4096]
        self.f.case["space"]["prefill_chunk"] = chunks
        entries = [
            self.entries[0] if n == 2048 else fx.priced(fx.variant(self.plan, chunk=n))
            for n in chunks[:-1]
        ]
        book = budget.book(entries, reviews=[self.prior], before=DAY)
        rows = []
        for _ in range(2):
            req = self.runner.replay(book, rows, before=DAY)["decision"]["request"]
            rows.append(self.f.simulate(req, (1.15, 1.3)))
        data, actual, audit = self.day(book, receipts=rows, calibration_audit=True)
        reference = self.runner.replay(book, rows, before=DAY, calibration_audit=True)
        self.assertEqual(digest(actual), digest(reference))
        draws = audit["draws"]
        self.assertEqual([x["completed"] for x in draws], [0, 1, 2])
        self.assertEqual(draws[-1]["change"], "direct_hold")
        self.assertEqual(draws[-1]["spent_ns"], 174080000000)
        self.assertEqual(draws[-1]["reviewed"]["method"], "two")
        self.assertEqual(draws[-1]["baseline"]["method"], "two")
        self.assertEqual(draws[-1]["baseline"]["candidate"], next(iter(book["recall"]["held"])))
        self.assertEqual(actual["decision"]["request"]["treatment"]["prefill_chunk"], 3072)
        self.assertEqual(
            draws[-1]["reviewed"]["candidate"], actual["decision"]["request"]["candidate"]
        )
        self.assertEqual(self.measure([data])["days"][0]["draws"], draws)

    def test_date_binding_and_independent_execution_required(self):
        day, _, _ = self.day(self.book)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.measure([day, day])
        with self.assertRaisesRegex(ValueError, "changed dated review"):
            self.measure([dict(day, audit_sha256=digest("wrong"))])
        with self.assertRaisesRegex(ValueError, "unpaired day"):
            self.measure([day], [dict(self.label, expected=retained(self.clean, "2024-03-02"))])
        reused = deepcopy(self.clean)
        reused["groups"][0] = self.prior["observation"]["groups"][0]
        with self.assertRaisesRegex(ValueError, "reused review"):
            self.measure([day], [dict(self.label, expected=retained(reused))])
        with self.assertRaisesRegex(ValueError, "dated offline"):
            self.runner.replay(self.book, _review_audit={})
        with self.assertRaisesRegex(ValueError, "historical holdout"):
            self.day(self.book, before="2024-02-29")

    def test_interrupt_charged_at_next_draw_without_advancing_forecasts(self):
        book = budget.book(self.entries)
        src = paid_prefix.allocation(book)
        self.f.case[paid_prefix.prefix.PIN] = digest(src["header"])

        def replay():
            return self.day(book, screen_allocation=src, screen_allocation_sha256=digest(src))

        _, initial, _ = replay()
        fee = 400
        src["screen_failures"].append(paid_prefix.interrupt(initial["decision"]["request"], 1, fee))
        day, actual, audit = replay()
        first, retry = audit["draws"]
        self.assertEqual(first["completed"], retry["completed"])
        self.assertEqual(actual["observations"], [])
        self.assertEqual(first["spent_ns"], 0)
        self.assertEqual(retry["interrupted"], 1)
        self.assertEqual(retry["spent_ns"], fee)
        self.assertEqual(retry["interrupted_ns"], fee)
        self.assertEqual(first["remaining_ns"] - retry["remaining_ns"], fee)
        self.assertEqual(self.measure([day])["days"][0]["draws"], audit["draws"])

    def test_followup_waits_for_shared_review_but_not_for_a_future_branch(self):
        manifest = self.label["accounting"]["task_manifest"]
        first = manifest["leases"][0]["start_ns"]
        for held in (False, True):
            book = self.book if held else budget.book(self.entries)
            source = paid_prefix.allocation(book)
            self.f.case[paid_prefix.prefix.PIN] = digest(source["header"])

            def replay():
                return self.day(
                    book, screen_allocation=source, screen_allocation_sha256=digest(source)
                )

            _, start, _ = replay()
            # Timeout ends just before the label starts. The review lands on
            # its first tick and must precede another draw on the same path.
            failed = paid_prefix.interrupt(start["decision"]["request"], first - 2, 4)
            self.assertEqual(failed["reviewed_ns"], first)
            source["screen_failures"].append(failed)
            day, _, audit = replay()
            self.assertEqual(audit["diverged"], held)
            if not held:
                with self.assertRaisesRegex(ValueError, "reviewed prefix"):
                    self.measure([day], [self.label])
            else:
                # The failure belongs only to the alternative candidate and
                # occurs after the first divergence. It cannot retime the draw.
                self.assertEqual(audit["draws"][-1]["interrupted"], 0)
                labelled = self.measure([day], [self.label])
                self.assertEqual(labelled["counts"]["possible_false_hold"], 1)

    def test_all_held_is_not_a_free_replacement(self):
        book = budget.book(self.entries[:1], reviews=[self.prior], before=DAY)
        data, result, audit = self.day(book)
        self.assertEqual(result["decision"]["action"], "no_candidate")
        self.assertIsNone(audit["draws"][-1]["reviewed"]["candidate"])
        measured = self.measure([data])
        self.assertEqual(measured["days"][0]["status"], "unscored")
        self.assertIsNone(measured["days"][0]["observed_pair"])

    def test_cli_build_and_replay_then_independently_pinned_daily_inputs(self):
        day, _, audit = self.day(self.book)
        root = self.f.root
        for key in ("case", "reserves", "policy"):
            (root / key).write_text(json.dumps(day[key]), encoding="utf-8")
        args = [
            "plan",
            str(root / "case"),
            str(joint.EXAMPLES / "communication"),
            "--before",
            DAY,
            "--rewrite-reserves",
            str(root / "reserves"),
            "--policy",
            str(root / "policy"),
            "--review-audit",
        ]
        saved = root / "checked"
        output = root / "impact.json"
        packed = root / "day.json"
        packed.write_text(json.dumps(day), encoding="utf-8")
        cmd = ["rewrite", "review-impact", "--day", str(packed), digest(day), "--out", str(output)]
        with redirect_stdout(StringIO()):
            joint.main(args + ["--out", str(saved)])
            joint.main(args + ["--replay", str(saved)])
            self.assertEqual(joint.load(saved / "review-audit.json"), audit)
            self.assertEqual(
                joint.load(saved / "report.json")["review_audit_sha256"], digest(audit)
            )
            joint.main(cmd)
            with self.assertRaisesRegex(ValueError, "independently pinned"):
                joint.main([digest("drift") if v == digest(day) else v for v in cmd])
        self.assertEqual(joint.load(output), self.measure([day]))


class Costs(unittest.TestCase):
    def test_followups_cannot_share_screen_or_diagnostic_proofs(self):
        # Isolate the cross-outcome join. Reconciliation emits fresh formal
        # identities and one auxiliary proof, alongside reusable task metadata.
        registry = {
            k + "_sha256": digest(k) for k in ("hardware", "clock", "allocation", "plan", "price")
        }
        book = dict(quotes={"k": {"plan_sha256": digest({})}}, entries=[dict(plan={})])
        seen = set()

        def replay(tag, proof, forbidden=()):
            def evaluate(entry, receipts, accounting, **kwargs):
                accounting["_blocked"].update([*registry.values(), digest(tag), digest(proof)])
                return dict(matched_reasons=[])

            label = dict(
                expected={}, receipts=[{}] * 4, accounting=dict(price={}, task_manifest=registry)
            )
            with (
                patch.object(impact, "_claim"),
                patch.object(impact.outcome, "evaluate", side_effect=evaluate),
            ):
                return impact._score(book, "k", label, set(forbidden), seen)

        replay("first", "diagnostic lease")
        replay("second", "screen release")
        for proof in ("diagnostic lease", "screen release"):
            with self.assertRaisesRegex(ValueError, "reused review"):
                replay("distinct", proof)
        with self.assertRaisesRegex(ValueError, "reused review"):
            replay("third", "same as draw", [impact.separation.fingerprint(digest("same as draw"))])
        self.assertEqual(len(seen), 4)

    def test_reservation_grid_matches_actual_task_admission(self):
        # Compare three separate paths. Planning maximizes a frozen reserve,
        # reconciliation checks previous starts plus the present balance, and
        # the later review scores the observed trajectory without replanning.
        checked = 0
        for n in (2, 4):
            for amounts, closed, losses in product(
                product((1, 5), repeat=4),
                product((1, 6), repeat=n),
                product((0, 3), repeat=min(n + 1, 4)),
            ):
                failed = list(losses) + [0] * (4 - len(losses))
                costs = dict(closed_ns=closed, failed_ns=failed, other_ns=10**14)
                quote = dict(total_ns=sum(amounts), plan_sha256="fixture")
                prior = dict(observation=dict(plan_sha256="fixture", section_costs=costs))
                fx.history.protect(quote, amounts, [prior])
                bill = dict(
                    usage=dict(receipts=[dict(card_ns=x) for x in closed]),
                    failures=dict(
                        attempts=[dict(step=i, card_ns=x) for i, x in enumerate(failed) if x]
                    ),
                )
                for cap in (sum(amounts), quote["total_ns"], quote["total_ns"] - 1):
                    now = sum(closed) + sum(failed) + sum(amounts[n:]) - cap
                    gap = max(budget.task._prefix(bill, amounts, cap), now)
                    result = impact._shortfall(amounts, cap, costs)
                    self.assertEqual(result["peak_required_ns"], quote["total_ns"])
                    self.assertEqual(result["observed_gap_ns"], gap)
                    status = "shortfall" if gap else ("covered" if n == 4 else "unknown")
                    self.assertEqual(result["status"], status)
                    checked += 1
        self.assertEqual(checked, 13824)

    def test_unknown_suffix_and_early_failures_bound_missing_shortfalls(self):
        def replay(closed, lost):
            observed = dict(closed_ns=closed, failed_ns=lost, other_ns=10**10)
            return impact._shortfall([10] * 4, 45, observed)

        partial = replay([5, 6], [0, 0, 0, 0])
        known = replay([5, 6], [0, 0, 16, 0])
        later = replay([5, 6, 12, 24], [0, 0, 0, 0])
        self.assertEqual(partial["status"], "unknown")
        for row, boundary in ((known, 2), (later, 4)):
            self.assertEqual(row["status"], "shortfall")
            self.assertEqual(row["peak_after_sections"], boundary)
            self.assertEqual(row["observed_gap_ns"], 2)

        def day(key, check):
            draw = dict(baseline=dict(candidate=key), reviewed=dict(candidate=key))
            result = dict(complete=False, reservation=check) if check else None
            return dict(draws=[draw], baseline_outcome=result, reviewed_outcome=result)

        stats = impact._coverage(
            [day("a", known), day("a", partial), day("b", None), day(None, None)]
        )
        self.assertEqual(
            (stats["candidate_days"], stats["missing"], stats["incomplete"]), (3, 1, 2)
        )
        self.assertEqual((stats["min_shortfalls"], stats["max_shortfalls"]), (1, 3))
        self.assertEqual(stats["unresolved"], 2)

    def test_quality_protocol_drift_cannot_mask_a_separate_performance_issue(self):
        # Isolate the protocol join. Both labels have already been classified
        # by the original-receipt validator in switch_rewrite_outcome_cases.
        original = {"arms": {}, "spec": {"stop": ["Question"]}, "observation_sha256": digest(1)}
        earlier = dict(
            observation={"plan_sha256": digest({})},
            review={"disposition": "defer"},
            quality={"contract": original},
        )
        quality = "independent_quality_rejection"
        lost = "old_best.batch16.regression.requests_per_s"
        book = dict(
            quotes={"k": {"plan_sha256": digest({})}},
            entries=[dict(plan={})],
            reviews=[earlier],
            recall={"held": {"k": [quality, lost]}},
        )
        contract = dict(original, observation_sha256=digest(2))
        record = dict(control="old_best", batches=[dict(stable=True)], valid_outputs=True)
        expected = dict(observation=record, quality={"contract": contract})
        label = dict(expected=expected, receipts=[{}] * 4, accounting=dict(price={}))

        def replay(flags):
            scored = impact.outcome._classify(record, [quality, *flags], [quality, lost])
            with (
                patch.object(impact, "_claim"),
                patch.object(impact.outcome, "evaluate", return_value=scored),
                patch.object(impact.history, "_regressions", return_value=flags),
            ):
                return impact._score(book, "k", label, set(), set())

        self.assertEqual(replay([])["status"], "repeat_failure")
        contract["spec"] = {"stop": []}
        self.assertEqual(replay([])["status"], "unscored")
        different = replay([lost])
        self.assertEqual(different["reasons"], ["stable_same_control_decline"])
        self.assertEqual(different["matched_reasons"], [lost])

    def test_delta_uses_only_two_complete_formal_leases(self):
        a = dict(complete=True, formal_ns=12, failure_ns=4)
        b = dict(complete=True, formal_ns=15, failure_ns=1)
        self.assertEqual(impact._pair(a, b), dict(formal_delta_ns=3, failure_delta_ns=-3))
        for missing in (None, dict(a, complete=False), dict(a, formal_ns=None)):
            self.assertIsNone(impact._pair(missing, b))
            self.assertIsNone(impact._pair(b, missing))
