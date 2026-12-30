"""Paired workload evidence, independent decisions and a fresh offline screen."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_rewrite_history_fixtures import build, paid, tasks

with patch.object(sys, "path", [str(paid.ROOT / "scripts"), *sys.path]):
    import switch_rewrite_history as history

digest = paid.digest
budget = paid.budget


def signed(record, *, decision="defer", rejection=None):
    review = dict(
        observation_sha256=digest(record),
        reviewer_sha256=digest("fixture-reviewer"),
        disposition=decision,
        quality_rejection_sha256=rejection,
    )
    return dict(observation=record, review=review, review_sha256=digest(review))


def retained(record, reviewed="2024-02-29"):
    item = signed(record, decision="retain")
    item["review"].update(observed_on="2024-02-28", reviewed_on=reviewed)
    item["review_sha256"] = digest(item["review"])
    return item


def variant(plan, *, chunk=None, hardware=None):
    out = deepcopy(plan)
    pre = out.pop("preflight")
    if hardware is not None:
        for arm in out["arms"].values():
            arm["hardware_sha256"] = digest(hardware)
    else:
        out["arms"]["new_optimized"]["runtime_sha256"] = digest(["updated", chunk])
    if chunk is not None:
        pre["profiles"]["configs"]["new_optimized"]["prefill_chunk"] = chunk
    out["preflight"] = paid.prep._build(out, pre["profiles"], pre["tokens"], pre["manifests"])
    return out


def priced(plan):
    return dict(plan=plan, price=paid.example_price(plan))


class RewriteHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.plan, cls.chain, cls.bill = build(cls.root)
        cls.result, cls.record = history.observe(
            cls.plan,
            *cls.chain[2:],
            prior=cls.chain[0],
            prior_coverage=cls.chain[1],
            accounting=cls.bill,
        )
        cls.original = priced(cls.plan)
        cls.alternate = priced(variant(cls.plan, chunk=3072))
        cls.entries = [cls.original, cls.alternate]
        cls.book = budget.book(cls.entries, reviews=[signed(cls.record)])

    def setUp(self):
        self.f = paid.fixtures.Decisions()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        config = deepcopy(self.plan["preflight"]["profiles"]["new"])
        config["workloads"] = self.f.case["workloads"]
        config["space"]["prefill_chunk"] = [2048, 4096, 3072]
        config["price"] = dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000)
        self.f.case = config

    def replay(self, book, rows=(), **kw):
        f = self.f
        f.case[budget.PIN] = digest(book)
        f.policy.update(case_sha256=digest(f.case))
        return paid.rank.plan(
            f.case,
            paid.switch_space.enumerate_space(f.case),
            f.profile,
            f.policy,
            rows,
            root=f.root,
            rewrite_reserves=book,
            **kw,
        )

    def test_two_pairs_are_separate_and_fixture_never_counts_as_engine(self):
        result = self.result
        self.assertTrue(result["coverage"]["full_chain"] and result["rank_steps_checked"])
        self.assertEqual(self.record["receipts"], list(map(digest, self.chain)))
        self.assertEqual(self.record["control"], "old_best")
        self.assertEqual(self.record["charged_ns"], result["separation"]["task"]["charged_ns"])
        self.assertEqual(result["separation"]["budget_reasons"], ["diagnostic_only"])
        for row in result["fixed_batch_matrix"]:
            for name in ("new_native", "old_best"):
                self.assertEqual(row[name]["status"], "unmeasured")
        self.assertFalse(
            result["ready_for_old_best"] or result["quality_evidence"] or result["service_evidence"]
        )
        with self.assertRaisesRegex(ValueError, "new-model fixed-batch checks"):
            paid.q._require_front(self.plan, *self.chain[:2])

    def test_reviewed_pooled_only_loss_survives_recall_and_legacy_stays_separate(self):
        record = deepcopy(self.record)
        cell = record["batches"][-1]
        cell["ratios"] = {name: 1.0 for name in cell["ratios"]}
        cell["pooled_margins"] = dict.fromkeys(history.metrics._LATENCIES, 0.0)
        cell["pooled_margins"].update(tokens_per_s=0.1, requests_per_s=-1e-18)
        book = budget.book(self.entries, reviews=[signed(record)])
        self.assertEqual(
            list(book["recall"]["held"].values()), [["old_best.batch16.regression.requests_per_s"]]
        )
        self.assertEqual(
            self.replay(book)["decision"]["request"]["treatment"]["prefill_chunk"], 3072
        )
        rates = deepcopy(record)
        rates["review_code_sha256"] = history._RATES_ONLY
        with self.assertRaisesRegex(ValueError, "history fields"):
            budget.book(self.entries, reviews=[signed(rates)])
        for batch in rates["batches"]:
            for name in history.metrics._LATENCIES:
                del batch["pooled_margins"][name]
        self.assertEqual(
            budget.book(self.entries, reviews=[signed(rates)])["recall"]["held"],
            book["recall"]["held"],
        )
        for batch in record["batches"]:
            del batch["pooled_margins"]
        with self.assertRaisesRegex(ValueError, "history fields"):
            budget.book(self.entries, reviews=[signed(record)])
        record["review_code_sha256"] = history._MEDIAN_ONLY
        self.assertEqual(
            budget.book(self.entries, reviews=[retained(record)])["recall"]["held"], {}
        )

    def test_pooled_latency_only_veto_needs_the_new_review_and_comparable_metric(self):
        record = deepcopy(self.record)
        cell = record["batches"][-1]
        cell["ratios"] = {
            name: 1.0 if value is not None else None for name, value in cell["ratios"].items()
        }
        cell["pooled_margins"] = {
            name: (0.0 if value is not None else None)
            for name, value in cell["pooled_margins"].items()
        }
        cell["pooled_margins"]["ttft_p95_ms"] = -1e-18
        book = budget.book(self.entries, reviews=[signed(record)])
        self.assertEqual(
            list(book["recall"]["held"].values()), [["old_best.batch16.regression.ttft_p95_ms"]]
        )
        self.assertEqual(
            self.replay(book)["decision"]["request"]["treatment"]["prefill_chunk"], 3072
        )
        self.assertEqual(
            budget.book(self.entries, reviews=[retained(record)])["recall"]["held"], {}
        )
        for bad in (None, True, 1.2):
            cell["pooled_margins"]["ttft_p95_ms"] = bad
            with self.assertRaisesRegex(ValueError, "pooled margin"):
                budget.book(self.entries, reviews=[signed(record)])

    def test_review_changes_the_screen_without_labels_or_a_second_debit(self):
        fresh = self.replay(budget.book(self.entries))["decision"]
        result = self.replay(self.book)
        current = result["decision"]
        self.assertEqual(fresh["request"]["treatment"]["prefill_chunk"], 2048)
        self.assertEqual(current["request"]["treatment"]["prefill_chunk"], 3072)
        self.assertEqual(result["observations"], [])
        self.assertNotIn("prior_sha256", current["request"])
        self.assertEqual(current["screen_budget"]["spent_ns"], 0)
        self.assertEqual(
            current["screen_budget"]["remaining_ns"], fresh["screen_budget"]["remaining_ns"]
        )
        self.assertEqual(current["request"]["rewrite_history_sha256"], digest(self.book))
        reasons = current["held"][fresh["request"]["candidate"]]
        self.assertIn("old_best.batch16.regression.requests_per_s", reasons)
        self.assertTrue(all(r.startswith("old_best.batch16.") for r in reasons))
        self.assertNotIn(self.record["proofs"][0], json.dumps(result))
        self.assertNotIn(self.record["groups"][0], json.dumps(result))
        raw = self.f.simulate(current["request"])
        self.assertEqual(self.replay(self.book, [raw])["decision"]["action"], "screening_pass")
        with self.assertRaises(ValueError):
            self.replay(budget.book(self.entries), [raw])

    def test_two_step_lookahead_replays_identical_paid_prefix_without_the_deferred_choice(self):
        chunks = [128, 256, 512, 1024, 2048, 3072, 4096]
        self.f.case["space"]["prefill_chunk"] = chunks
        entries = [
            self.original if n == 2048 else priced(variant(self.plan, chunk=n)) for n in chunks[:-1]
        ]
        for disposition, selected in (("retain", 2048), ("defer", 3072)):
            with self.subTest(disposition=disposition):
                book = budget.book(entries, reviews=[signed(self.record, decision=disposition)])
                rows = []
                for i, expected in enumerate((128, 256, selected)):
                    result = self.replay(book, rows)
                    decision = result["decision"]
                    self.assertEqual(len(result["observations"]), i)
                    self.assertEqual(decision["request"]["treatment"]["prefill_chunk"], expected)
                    if disposition == "defer":
                        self.assertNotIn(
                            2048, [r["settings"]["prefill_chunk"] for r in decision["ranking"]]
                        )
                    if i < 2:
                        rows.append(self.f.simulate(decision["request"], (1.15, 1.3)))
                    else:
                        self.assertEqual(decision["method"], "two")
                        self.assertEqual(decision["screen_budget"]["spent_ns"], 174080000000)
                        if disposition == "defer":
                            leader, *others = decision["ranking"]
                            self.assertEqual(
                                {r["settings"]["prefill_chunk"] for r in others}, {512, 1024}
                            )
                            for other in others:
                                self.assertEqual(leader["two"], other["two"])
                                self.assertGreater(leader["one"], other["one"])

    def test_actual_prefix_and_new_remaining_quote_change_admission_without_a_debit(self):
        # Original 357-line schedule, byte tokenizer fixture and synthetic clocks.
        # The completed total looks affordable. The first handoff would not be.
        costs = self.record["section_costs"]
        self.assertEqual(costs["closed_ns"], [146688000400, 18096000400, 146568000400, 17976000400])
        self.assertEqual(costs["failed_ns"], [0] * 4)
        self.assertEqual(costs["other_ns"], 0)
        price = paid.example_price(
            self.plan,
            prefill_tps=2640000,
            decode_tps=2640000,
            startup_ns=0,
            release_ns=0,
            group_ns=0,
        )
        entry = dict(plan=self.plan, price=price)
        opts = dict(entries=[entry], reviews=[retained(self.record)], before="2024-03-01")
        plain = budget.book(**opts)
        safe = budget.book(**opts, reserve_history=True)
        key, quote = next(iter(safe["quotes"].items()))
        base = plain["quotes"][key]["total_ns"]
        self.assertEqual(base, 329329244544)
        self.assertLess(sum(costs["closed_ns"]), base)
        self.assertEqual(quote["total_ns"], base + 613949552)
        guard = quote["history_reserve"]
        self.assertEqual((guard["matched"], guard["full"]), (1, 1))
        self.assertEqual(guard["peak"]["after_sections"], 1)
        self.assertEqual(guard["peak"]["remaining_ns"], 183255193696)
        screen = 87040000000

        def replay(book, limit, rows=()):
            self.f.case["price"].update(card_seconds=limit / 10**9, remaining_card_ns=limit)
            return self.replay(book, rows, before=opts["before"])

        limit = screen + quote["total_ns"]
        self.assertEqual(replay(plain, screen + base)["decision"]["action"], "screen")
        for cap in (screen + base, limit - 1):
            step = replay(safe, cap)["decision"]
            self.assertEqual(step["action"], "budget_review")
            self.assertEqual(step["screen_budget"]["spent_ns"], 0)
        start = replay(safe, limit)["decision"]
        self.assertEqual(
            start["request"]["rewrite_reserve_sha256"], digest(start["rewrite_validation"])
        )
        result = replay(safe, limit, [self.f.simulate(start["request"])])
        self.assertEqual(result["decision"]["action"], "screening_pass")
        args = dict(limit_ns=quote["total_ns"], decision=result, history_reserves=safe)
        bill = budget.account(**entry, **args)
        self.assertEqual((bill["paid_ns"], bill["outstanding_ns"]), (0, base))
        self.assertIsNone(bill["cost_variance"]["summary"])
        self.assertFalse(bill["service_evidence"])
        screens = tasks.screening.example_screen_ledger(
            self.plan, result, start_ns=self.record["released_ns"] + 1
        )
        shared = dict(**entry, **args, screen_ledger=screens)
        for missing in (0, 1):
            final = tasks.run(shared, tasks.register(shared, limit - missing))
            self.assertEqual(final["task"]["prior_shortfall_ns"], missing)
            self.assertEqual(final["fits_full_protocol"], missing == 0)
            self.assertEqual(final["task"]["charged_ns"], screen)
            self.assertEqual(final["outstanding_ns"], base)
        lease = screens["leases"][0]
        lease["end_ns"] = lease["start_ns"] + screen // lease["devices"] + 1
        later = tasks.run(shared, tasks.register(shared, limit))
        self.assertEqual(later["shortfall_ns"], lease["devices"])
        self.assertIn("previous_task_budget", later["reasons"])
        with self.assertRaisesRegex(ValueError, "price at handoff"):
            budget.account(**self.original, **args)
        changed = deepcopy(result)
        changed["decision"]["rewrite_validation"]["total_ns"] = base
        with self.assertRaisesRegex(ValueError, "handoff"):
            budget.account(**entry, **dict(args, decision=changed))
        with self.assertRaisesRegex(ValueError, "after holdout"):
            self.replay(safe, before="2024-02-29")

    def test_undated_late_different_and_unsplit_charges_cannot_inflate_price(self):
        day = "2024-03-01"
        with self.assertRaisesRegex(ValueError, "non-future"):
            budget.book(self.entries, reserve_history=True)
        with self.assertRaisesRegex(ValueError, "non-future"):
            budget.book(self.entries, reserve_history=True, before="9999-12-31")
        hidden = [retained(self.record, day), signed(self.record)]
        plain = budget.book(self.entries)
        opts = dict(before=day, reserve_history=True)
        self.assertEqual(digest(budget.book(self.entries, reviews=hidden, **opts)), digest(plain))
        current = budget.book(self.entries, reviews=[retained(self.record)], **opts)
        mixed = budget.book(self.entries, reviews=[*hidden, retained(self.record)], **opts)
        self.assertEqual(digest(mixed), digest(current))
        first, other = current["quotes"].values()
        self.assertEqual(first["history_reserve"]["margin_ns"], 0)
        self.assertEqual(other["history_reserve"]["matched"], 0)
        legacy = dict(self.record, review_code_sha256=history._UNCOSTED)
        legacy["batches"] = deepcopy(legacy["batches"])
        for cell in legacy["batches"]:
            del cell["pooled_margins"]
        del legacy["section_costs"]
        old = budget.book([self.original], reviews=[retained(legacy)], **opts)
        self.assertEqual(old["recall"]["records"][0]["status"], "retain")
        self.assertEqual(next(iter(old["quotes"].values()))["history_reserve"]["matched"], 0)
        for bad in ([1, 1], [True, 1, 1, 1], [-1, 0, 0, 0]):
            row = deepcopy(self.record)
            row["section_costs"]["failed_ns"] = bad
            with self.assertRaisesRegex(ValueError, "section costs"):
                budget.book(self.entries, reviews=[retained(row)], **opts)

    def test_prefix_peak_counts_failures_once_without_splicing_experiments(self):
        def row(costs, failure):
            data = dict(closed_ns=costs, failed_ns=failure, other_ns=10**12)
            return dict(observation=dict(plan_sha256="plan", section_costs=data))

        quote = dict(plan_sha256="plan", total_ns=40)
        runs = [row([20, 10, 5, 5], [0, 0, 0, 0]), row([1, 18], [0, 0, 8, 0])]
        history.protect(quote, [10] * 4, runs)
        self.assertEqual(quote["total_ns"], 50)
        self.assertEqual(quote["history_reserve"]["full"], 1)
        self.assertEqual(quote["history_reserve"]["peak"]["failure_ns"], 0)
        quote = dict(plan_sha256="plan", total_ns=40)
        history.protect(quote, [10] * 4, runs[1:])
        self.assertEqual(quote["total_ns"], 47)
        self.assertEqual(quote["history_reserve"]["peak"]["failure_ns"], 8)

    def test_retain_or_defer_all_and_no_future_reviews_in_a_holdout(self):
        single = [self.original]
        held = budget.book(single, reviews=[signed(self.record)])
        output = self.replay(held)["decision"]
        self.assertEqual(output["action"], "no_candidate")
        self.assertNotIn("request", output)
        keep = budget.book(single, reviews=[signed(self.record, decision="retain")])
        self.assertEqual(self.replay(keep)["decision"]["action"], "screen")
        with self.assertRaisesRegex(ValueError, "historical holdout"):
            self.replay(keep, before="2026-01-01")
        with self.assertRaisesRegex(ValueError, "offline planning"):
            budget.attach(
                {**self.f.case, budget.PIN: digest(keep)}, dict(scope="service"), {}, keep
            )

    def test_history_match_requires_exact_workload_hardware_and_runtime(self):
        for other in (variant(self.plan), variant(self.plan, hardware="different device")):
            new = budget.book([priced(other)], reviews=[signed(self.record)])
            self.assertEqual(new["recall"]["records"][0]["status"], "different_plan")
            self.assertFalse(new["recall"]["held"])
        wrong = deepcopy(self.record)
        wrong["dataset_sha256"] = digest("unrelated")
        with self.assertRaisesRegex(ValueError, "incomplete fixed-batch"):
            budget.book(self.entries, reviews=[signed(wrong)])
        wrong = dict(self.record, scope="offline_engine")
        with self.assertRaisesRegex(ValueError, "cannot mix"):
            budget.book(self.entries, reviews=[signed(wrong)])

    def test_reused_or_edited_history_rejected_before_selecting(self):
        good = signed(self.record)
        with self.assertRaisesRegex(ValueError, "repeated historical"):
            budget.book(self.entries, reviews=[good, good])
        for kind in ("observation", "review", "review_sha256"):
            bad = deepcopy(good)
            if kind == "observation":
                bad[kind]["batches"][0]["ratios"]["requests_per_s"] = 0.1
            elif kind == "review":
                bad[kind]["disposition"] = "retain"
            else:
                bad[kind] = digest("different")
            with self.assertRaisesRegex(ValueError, "independent review"):
                budget.book(self.entries, reviews=[bad])
        bad = deepcopy(self.book)
        bad["recall"]["held"].clear()
        with self.assertRaisesRegex(ValueError, "prices or code changed"):
            self.replay(bad)

    def test_no_defer_for_unstable_measurement_or_absent_ratio(self):
        bad = deepcopy(self.record)
        bad["batches"][-1]["stable"] = False
        with self.assertRaisesRegex(ValueError, "no stable decline"):
            budget.book(self.entries, reviews=[signed(bad)])
        with self.assertRaisesRegex(ValueError, "no stable decline"):
            budget.book(self.entries, reviews=[signed(dict(self.record, valid_outputs=False))])
        quality = signed(bad, rejection=digest("external quality rejection"))
        with self.assertRaisesRegex(ValueError, "need a replayed independent quality rejection"):
            budget.book(self.entries, reviews=[quality])
        bad = deepcopy(self.record)
        bad["batches"][-1]["ratios"]["requests_per_s"] = None
        with self.assertRaisesRegex(ValueError, "missing stable metric"):
            budget.book(self.entries, reviews=[signed(bad)])
        bad = dict(self.record, same_tokenizer=False)
        with self.assertRaisesRegex(ValueError, "incomparable"):
            budget.book(self.entries, reviews=[signed(bad)])

    def test_first_paid_and_interrupted_screens_follow_reviewed_releases(self):
        import switch_screen_prefix_cases as funding

        day = "2024-03-01"
        book = budget.book(
            [self.original], reviews=[retained(self.record)], before=day, reserve_history=True
        )
        source = funding.allocation(book)
        edge = self.record["released_ns"]
        self.assertEqual(self.record["clock_sha256"], source["header"]["clock_sha256"])
        self.f.case[funding.prefix.PIN] = digest(source["header"])

        def replay(data, rows=()):
            return self.replay(
                book,
                rows,
                screen_allocation=data,
                screen_allocation_sha256=digest(data),
                before=day,
            )["decision"]

        step = replay(source)
        request = step["request"]
        raw = self.f.simulate(request)
        for start in (edge - 1, edge):
            closed = funding.close(self.plan, self.f, step, raw, start=start)
            failed = funding.interrupt(request, start, 4)
            success = dict(source, leases=[closed])
            interrupted = dict(source, screen_failures=[failed])
            if start < edge:
                with self.assertRaisesRegex(ValueError, "overlap"):
                    replay(success, [raw])
                with self.assertRaisesRegex(ValueError, "interruption"):
                    replay(interrupted)
            else:
                self.assertEqual(replay(success, [raw])["action"], "screening_pass")
                retry = replay(interrupted)
                self.assertEqual(retry["action"], "screen")
                self.assertEqual(retry["screen_budget"]["settlement"]["settled_spent_ns"], 4)

    def test_handoff_checks_legacy_screen_chronology_and_new_proofs(self):
        import switch_screen_prefix_cases as funding

        book = budget.book([self.original], reviews=[retained(self.record)])
        request = self.replay(book)["decision"]["request"]
        passed = self.replay(book, [self.f.simulate(request)])
        cap = passed["decision"]["screen_budget"]["limit_ns"]
        args = dict(
            **self.original,
            decision=passed,
            history_reserves=book,
            limit_ns=passed["decision"]["screen_budget"]["remaining_ns"],
        )
        edge = self.record["released_ns"]

        def run(start, *, other=False, failed=None, reused=False):
            clock = digest("different clock") if other else self.record["clock_sha256"]
            screens = tasks.screening.example_screen_ledger(
                self.plan, passed, clock_sha256=clock, start_ns=start
            )
            if reused:
                old = self.bill["ledger"]["leases"][0]
                screens["leases"][0]["release_sha256"] = old["release_sha256"]
            params = dict(args, screen_ledger=screens)
            register = tasks.register(params, cap, interrupted=failed)
            register["clock_sha256"] = clock
            return tasks.run(params, register)

        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            run(edge - 1)
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            run(edge + 10, failed=[funding.interrupt(request, edge - 1, 4)])
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            run(edge, reused=True)
        self.assertTrue(run(edge)["fits_full_protocol"])
        self.assertTrue(run(1, other=True)["fits_full_protocol"])
        ok = run(edge + 10, failed=[funding.interrupt(request, edge, 4)])
        self.assertEqual(ok["task"]["actual_by_purpose_ns"]["screen_failure"], 4)

    def test_followup_handoff_needs_exact_history_and_fresh_executions(self):
        keep = budget.book([self.original], reviews=[signed(self.record, decision="retain")])
        req = self.replay(keep)["decision"]["request"]
        raw = self.f.simulate(req)
        passed = self.replay(keep, [raw])
        self.assertEqual(passed["decision"]["action"], "screening_pass")
        with self.assertRaisesRegex(ValueError, "private history"):
            budget._prior_executions(passed, None)
        with self.assertRaisesRegex(ValueError, "different prior"):
            budget._prior_executions(passed, self.book)
        prior = budget._prior_executions(passed, keep)
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            prior.check([], groups=[self.record["groups"][0]])
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            prior.check([], fingerprints=[self.record["proofs"][0]])
        bad = deepcopy(raw)
        old_id = self.chain[0]["batches"][0]["rounds"][0][0]["activation_sha256"]
        bad["cells"][0]["pairs"][0][0]["rank_proofs"]["0"] = old_id
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            self.replay(keep, [bad])
        with self.assertRaisesRegex(ValueError, "previous fixed-batch"):
            budget.account(
                self.plan,
                self.bill["price"],
                passed["decision"]["screen_budget"]["remaining_ns"],
                receipts=self.chain[:1],
                ledger=tasks.closed(paid.example_ledger(self.plan, self.chain[:1])),
                decision=passed,
                history_reserves=keep,
            )

    def test_unbound_task_no_history_and_no_measured_status(self):
        with self.assertRaisesRegex(ValueError, "pinned original task"):
            history.observe(self.plan, *self.chain[:2], accounting=None)
        with self.assertRaisesRegex(ValueError, "pinned original task"):
            history.observe(
                self.plan, *self.chain[:2], accounting=dict(self.bill, task_sha256=None)
            )
        bad = dict(self.record, receipts=self.record["receipts"][:2])
        with self.assertRaisesRegex(ValueError, "incomplete fixed-batch"):
            budget.book(self.entries, reviews=[signed(bad)])

    def test_cli_retains_a_failed_front_pair_with_tail_and_without_old_best(self):
        front, coverage = deepcopy(self.chain[:2])
        for pair in front["batches"][1]["rounds"]:
            for arm in pair:
                if arm["name"] == "new_native":
                    for group in arm["groups"]:
                        for row in group["requests"]:
                            row["visible_ns"][0] = row["first_ns"] = group["start_ns"] + 1_000_000
        ledger = tasks.closed(paid.example_ledger(self.plan, [front, coverage]))
        limit = self.bill["limit_ns"]
        manifest = tasks.register(
            dict(plan=self.plan, price=self.bill["price"], limit_ns=limit, ledger=ledger), limit
        )
        # Keep the large in-memory rank traces off disk. Replay with the real
        # report and task validators, and read the private output back from disk.
        files = {
            "plan": self.plan,
            "main": front,
            "tail": coverage,
            "price": self.bill["price"],
            "ledger": ledger,
            "task": manifest,
        }
        path = self.f.root / "unreviewed.json"
        with (
            patch.object(paid.q, "_load", side_effect=lambda p: files[p.name]),
            redirect_stdout(StringIO()) as out,
        ):
            paid.joint.main(
                [
                    "rewrite",
                    "report",
                    "plan",
                    "main",
                    "tail",
                    "--price",
                    "price",
                    "--limit-ns",
                    str(limit),
                    "--ledger",
                    "ledger",
                    "--task-manifest",
                    "task",
                    "--task-sha256",
                    digest(manifest),
                    "--history-out",
                    str(path),
                ]
            )
        report = json.loads(out.getvalue())
        record = paid.q._load(path)
        self.assertIn("front_failed", report["separation"]["budget_reasons"])
        self.assertFalse(report["ready_for_old_best"] or report["coverage"]["full_chain"])
        self.assertEqual(len(record["receipts"]), 2)
        self.assertEqual(report.pop("observation_sha256"), digest(record))
        self.assertEqual(digest(report), record["report_sha256"])
        data = budget.book(self.entries, reviews=[signed(record)])
        reasons = data["recall"]["records"][0]["reasons"]
        self.assertIn("new_native.batch5.regression.ttft_p95_ms", reasons)
        self.assertTrue(all(r.startswith("new_native.batch5.") for r in reasons))
        self.assertEqual(
            self.replay(data)["decision"]["request"]["treatment"]["prefill_chunk"], 3072
        )

    def test_cli_import_requires_observation_review_and_independent_digest(self):
        def put(name, value):
            file = self.f.root / name
            file.write_text(json.dumps(value), encoding="utf-8")
            return str(file)

        bundle = signed(self.record)
        path = self.f.root / "book.json"
        with redirect_stdout(StringIO()) as out:
            paid.joint.main(
                [
                    "rewrite",
                    "reserves",
                    "--entry",
                    put("p", self.plan),
                    put("price", self.bill["price"]),
                    "--history",
                    put("obs", self.record),
                    put("review", bundle["review"]),
                    bundle["review_sha256"],
                    "--out",
                    str(path),
                ]
            )
        brief = json.loads(out.getvalue())
        self.assertEqual(brief[budget.PIN], digest(paid.q._load(path)))
        self.assertEqual(brief["recall"]["records"][0]["status"], "defer")
        self.assertNotIn(self.record["proofs"][0], out.getvalue())
