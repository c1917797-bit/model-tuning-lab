"""Private synthetic allocation register, replayed against the pinned benchmark protocol."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import unittest
from unittest.mock import Mock

import switch_rewrite_separation_cases as fx
import switch_screen_leases_cases as screening

paid, budget, digest = fx.paid, fx.budget, fx.digest


def closed(rows):
    for lease in rows["leases"]:
        lease["release_sha256"] = digest(["proof", lease["lease_sha256"]])
    return rows


def register(args, limit, *, interrupted=None, diagnostic=()):
    def pin(name):
        return digest(args[name]) if args.get(name) is not None else None

    def leases(key):
        return (args.get(key) or {}).get("leases", [])

    interrupted = interrupted or []
    slot = []
    failed = [
        lease for a in (args.get("failures") or {}).get("attempts", []) for lease in a["leases"]
    ]
    for purpose, entries in [
        ("screen", leases("screen_ledger")),
        ("screen_failure", interrupted),
        ("benchmark", leases("ledger")),
        ("failure", failed),
        ("diagnostic", diagnostic),
    ]:
        for lease in entries:
            slot.append(
                dict(
                    purpose=purpose,
                    lease_sha256=lease["lease_sha256"],
                    release_sha256=lease["release_sha256"],
                    devices=lease["devices"],
                    start_ns=lease["start_ns"],
                    end_ns=lease["end_ns"],
                )
            )
    slot.sort(key=lambda r: r["start_ns"])
    result = dict(
        schema="switch-rewrite-task/v1",
        allocation_sha256=digest("one shared allocation"),
        hardware_sha256=args["plan"]["arms"]["new_native"]["hardware_sha256"],
        clock_sha256=digest("example clock"),
        plan_sha256=pin("plan"),
        price_sha256=pin("price"),
        benchmark_limit_ns=args["limit_ns"],
        limit_ns=limit,
        decision_sha256=pin("decision"),
        screen_ledger_sha256=pin("screen_ledger"),
        diagnostic_sha256=args.get("diagnostic_sha256"),
        ledger_sha256=pin("ledger"),
        failures_sha256=pin("failures"),
        screen_failures=interrupted,
        leases=slot,
    )
    directory = args.get("diagnostic")
    if directory and (directory / fx.series.REVIEW).is_file():
        result["diagnostic_review_sha256"] = digest(paid.q._load(directory / fx.series.REVIEW))
    return result


def run(kw, m, **other):
    return budget.account(**kw, task_manifest=m, task_sha256=digest(m), **other)


class TaskAllocation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx.Separation.setUpClass()
        cls.addClassCleanup(fx.Separation.doClassCleanups)
        sample = fx.Separation()
        sample.setUp()
        cls.addClassCleanup(sample.doCleanups)
        cls.root = sample.folder
        cls.diag = sample
        kw, rows, _ = sample.screen()
        decision = kw["decision"]
        screens = screening.example_screen_ledger(kw["plan"], decision, start_ns=1000)
        cls.args = dict(kw, screen_ledger=screens)
        cls.debit = decision["decision"]["screen_budget"]["spent_ns"]
        cls.price = budget.cost.estimate(kw["plan"], kw["price"])["total_ns"]
        cls.cap = cls.debit + cls.price
        cls.trace = sample.failed_pass()
        cls.diag_rows = fx.series.read_bill(cls.trace["diagnostic"])["leases"]
        cls.trace.pop("ledger")
        cls.trace.update(
            plan=sample.plan, limit_ns=budget.cost.estimate(sample.plan, sample.price)["total_ns"]
        )
        # Move the first original synthetic section after both screen leases.
        offset = screens["leases"][-1]["end_ns"]
        for arm in paid.samples._arms(rows[0]):
            for group in arm["groups"]:
                group["start_ns"] += offset
                for request in group["requests"]:
                    for field in ("first_ns", "last_ns", "end_ns"):
                        request[field] += offset
        cls.rows = rows
        cls.ledger = closed(paid.example_ledger(kw["plan"], rows))

    def test_profile_floor_is_not_zero_and_shared_limit_rejects_one_ns_short(self):
        kw = self.trace
        limit = kw["limit_ns"]
        raw = fx.series.inspect(
            paid.q._load(self.root / "probe.json"),
            kw["diagnostic"],
            ledger=fx.series.read_bill(kw["diagnostic"]),
        )
        floor = raw["total_charged_ns"]
        self.assertGreater(floor, raw["total_lease_card_ns"])
        m = register(kw, limit, diagnostic=self.diag_rows)
        bill = run(kw, m)
        self.assertEqual((bill["benchmark_shortfall_ns"], bill["shortfall_ns"]), (0, floor))
        self.assertEqual(bill["task"]["actual_ns"], 126)
        self.assertFalse(bill["fits_full_protocol"])
        self.assertIn("task_budget", bill["reasons"])
        self.assertEqual(run(kw, dict(m, limit_ns=limit + floor - 1))["shortfall_ns"], 1)
        self.assertTrue(run(kw, dict(m, limit_ns=limit + floor))["fits_full_protocol"])
        with self.assertRaisesRegex(ValueError, "missing or different task"):
            run({k: v for k, v in kw.items() if not k.startswith("diagnostic")}, m)

    def test_screen_fee_not_charged_twice_or_refunded_and_drift_stops_before_callback(self):
        kw = self.args
        m = register(kw, self.cap)
        bill = run(kw, m)
        self.assertTrue(bill["separation"]["screen_lease_verified"])
        self.assertEqual(bill["task"]["charged_ns"], self.debit)
        self.assertEqual(bill["task"]["additional_screen_ns"], 0)
        self.assertTrue(bill["fits_full_protocol"])
        self.assertEqual(bill["task"]["available_for_benchmark_ns"], self.price)
        m["limit_ns"] -= 1
        self.assertEqual(run(kw, m)["shortfall_ns"], 1)
        with self.assertRaisesRegex(ValueError, "pinned task"):
            budget.account(**kw, task_manifest=m, task_sha256=digest("other"))
        callback = Mock()
        with self.assertRaisesRegex(ValueError, "no affordable"):
            budget.collect_next(**kw, task_manifest=m, task_sha256=digest(m), activate=callback)
        callback.assert_not_called()

    def test_actual_slow_screen_reduces_the_already_debited_handoff(self):
        kw = deepcopy(self.args)
        last = kw["screen_ledger"]["leases"][-1]
        charge = kw["decision"]["decision"]["screen_budget"]["screen_charges_ns"][-1]
        last["end_ns"] = last["start_ns"] + charge // last["devices"] + 100
        extra = (last["end_ns"] - last["start_ns"]) * last["devices"] - charge
        bill = run(kw, register(kw, self.cap))
        self.assertEqual(bill["task"]["additional_screen_ns"], extra)
        self.assertEqual(bill["shortfall_ns"], extra)
        last["end_ns"] += kw["limit_ns"]
        much = run(kw, register(kw, 10**18))
        self.assertFalse(much["fits_full_protocol"])
        self.assertEqual(much["task"]["total_overrun_ns"], 0)

    def test_paid_screen_interruption_identity_review_and_cost(self):
        kw = self.args
        row = dict(
            step=0,
            request_sha256=digest(kw["decision"]["requests"][0]),
            reason="timeout",
            start_ns=20,
            end_ns=200,
            devices=4,
            reviewed_ns=210,
            review_sha256=digest("review"),
            lease_sha256=digest("prior lease"),
            release_sha256=digest("prior release"),
            failure_sha256=digest("failed screen"),
            sample_proofs=[digest("aborted sample")],
        )
        m = register(kw, self.cap, interrupted=[row])
        bill = run(kw, m)
        self.assertEqual(bill["shortfall_ns"], 720)
        self.assertEqual(bill["task"]["actual_by_purpose_ns"]["screen_failure"], 720)
        for key, value in (
            ("reviewed_ns", 200),
            ("request_sha256", digest("other")),
            ("sample_proofs", kw["decision"]["verified_ids"][:1]),
            ("review_sha256", row["release_sha256"]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                run(kw, register(kw, self.cap, interrupted=[dict(row, **{key: value})]))

    def test_missing_and_changed_register_or_prior_snapshot(self):
        kw = dict(self.args, receipts=self.rows, ledger=self.ledger)
        first = run(self.args, register(self.args, self.cap))
        m = register(kw, self.cap)
        bill = run(kw, m, previous_account=first)
        self.assertEqual(bill["task"]["incremental_charged_ns"], bill["paid_ns"])
        self.assertEqual(bill["task"]["lease_count"], 3)
        with self.assertRaisesRegex(ValueError, "missing previous task"):
            budget.account(
                **{k: v for k, v in kw.items() if k != "screen_ledger"}, previous_account=first
            )
        with self.assertRaisesRegex(ValueError, "changed task scope"):
            run(kw, dict(m, limit_ns=self.cap + 1), previous_account=first)
        with self.assertRaisesRegex(ValueError, "omitted"):
            run(kw, dict(m, leases=m["leases"][1:]))
        with self.assertRaisesRegex(ValueError, "omitted"):
            run(kw, dict(m, leases=m["leases"] + m["leases"][:1]))
        with self.assertRaisesRegex(ValueError, "task clock"):
            run(kw, dict(m, clock_sha256=digest("other")))
        with self.assertRaisesRegex(ValueError, "missing or different"):
            run({k: v for k, v in kw.items() if k not in ("screen_ledger", "decision")}, m)
        retro = run(kw, dict(m, limit_ns=self.cap - 1))
        self.assertEqual(retro["task"]["shortfall_ns"], 0)
        self.assertEqual(retro["task"]["prior_shortfall_ns"], 1)
        self.assertIn("previous_task_budget", retro["reasons"])

    def test_screen_vs_benchmark_window_and_release(self):
        kw = dict(self.args, receipts=self.rows, ledger=deepcopy(self.ledger))
        lease = kw["ledger"]["leases"][0]
        lease["start_ns"] = kw["screen_ledger"]["leases"][-1]["end_ns"] - 1
        with self.assertRaisesRegex(ValueError, "overlapping cross-purpose"):
            run(kw, register(kw, self.cap))
        lease["start_ns"] += 1
        lease["release_sha256"] = kw["screen_ledger"]["leases"][0]["release_sha256"]
        with self.assertRaisesRegex(ValueError, "execution proof reused"):
            run(kw, register(kw, self.cap))

    def test_omitted_failed_formal_attempt_and_task_cli(self):
        kw = dict(plan=self.args["plan"], price=self.args["price"], limit_ns=self.price)
        failed = paid.example_failures(kw["plan"], [], None)
        closed(failed["attempts"][0])
        full = dict(kw, failures=failed)
        m = register(full, self.price)
        with self.assertRaisesRegex(ValueError, "missing or different"):
            run(kw, m)

        def put(name, obj):
            fx.save(self.root / name, obj)
            return str(self.root / name)

        result = self.root / "budget.json"
        with redirect_stdout(StringIO()):
            budget.main(
                [
                    "budget",
                    put("plan", kw["plan"]),
                    put("price", kw["price"]),
                    "--limit-ns",
                    str(self.price),
                    "--failures",
                    put("fail", failed),
                    "--task-manifest",
                    put("manifest", m),
                    "--task-sha256",
                    digest(m),
                    "--out",
                    str(result),
                ]
            )
        bill = json.loads(result.read_bytes())
        self.assertEqual(bill["task"]["actual_ns"], 400)
        self.assertIn("failure_review", bill["reasons"])
        self.assertIn("task_budget", bill["reasons"])

    def test_profile_retry_linked_screen_and_actual_primary_share_one_allocation(self):
        import switch_screen_prefix_cases as funding

        # Rebuild a second raw diagnostic after the failed activation in pass1.
        helper = fx.fx
        sample = self.diag
        folder = self.root / "pass2"
        folder.mkdir()
        bundle = helper.build(folder, sample.plan, sample.rows)
        req = bundle["request"] = paid.q._load(self.root / "probe.json")
        clock = digest("example clock")
        prior = fx.series.before(req, folder, clock)
        with fx.usage.journal(folder, prior.request, clock, history=prior) as log:
            for i, rec in enumerate(bundle["records"]):
                arm = rec["arm"]
                arm["sample_nonce"] = digest(["separate pass", i])
                key = helper.link.metrics.sample_id(
                    arm["arm_sha256"], "msprof", arm["sample_nonce"]
                )
                rec["export"]["sample_sha256"] = arm["sample_sha256"] = key
                for group in arm["groups"]:
                    group["execution"]["sample_sha256"] = key
                log.write("begin", index=i, started_ns=rec["started_ns"], sample_sha256=key)
                log.write("active", activation_sha256=arm["activation_sha256"])
                log.write("release", released_ns=rec["released_ns"])
                log.write("accept", record_sha256=digest(rec))
            log.write("done")
        bundle["journal"] = fx.usage.read(folder)
        end = bundle["records"][-1]["released_ns"] + 1
        lease = fx.closed(
            req,
            bundle["journal"],
            clock_sha256=clock,
            start_ns=100,
            end_ns=end,
            lease_sha256=digest("pass2 lease"),
            release_sha256=digest("pass2 release"),
        )
        lease["clock_sha256"] = clock
        bundle["leases"] = lease
        fx.save(folder / fx.series.BILL, lease)
        fx.save(folder / helper.probe.MANIFEST, bundle)
        case = helper.make_case(bundle)
        # The independent compute trace supports a larger chunk, not the diagnostic arm.
        source = deepcopy(paid.RewriteBudget.plan)
        case["space"]["max_num_batched_tokens"].append(32768)
        source["preflight"]["profiles"]["configs"]["new_optimized"]["max_num_batched_tokens"] = (
            32768
        )
        source["arms"]["new_optimized"]["runtime_sha256"] = digest(["synthetic", 8192, 32768])
        selected, sections = paid.traced_fixture(source, optimized_chunk=8192)
        narrow = deepcopy(selected)
        p = narrow.pop("preflight")
        p["profiles"]["configs"]["new_optimized"]["max_num_batched_tokens"] = 16384
        narrow["arms"]["new_optimized"]["runtime_sha256"] = digest(["synthetic", 8192, 16384])
        failed = paid.prep._build(narrow, p["profiles"], p["tokens"], p["manifests"])
        self.assertFalse(failed["feasible"])
        self.assertIn(
            "first_prefill_budget", failed["capacity"]["new_optimized"]["batches"][-1]["reasons"]
        )
        price = paid.example_price(selected)
        book = budget.book([dict(plan=selected, price=price)])
        case[budget.PIN] = digest(book)
        source = funding.allocation(book, cap=10**16, diagnostic=digest(bundle))
        case[funding.prefix.PIN] = digest(source["header"])
        case["price"] = dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000)
        profile = helper.link.profile(case, folder)
        trial = helper.Decisions()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        trial.case = case
        trial.ref = [
            [
                dict(id=j, prompt_sha256=digest(["independent", j]), answer_sha256=digest([1, 2]))
                for j in range(16)
            ]
        ]
        trial.policy = dict(
            helper.joint.defaults(case, profile),
            output_mode="natural",
            references=[digest(trial.ref[0])],
        )

        def select(history):
            return helper.joint.rank.plan(
                case,
                helper.joint.switch_space.enumerate_space(case),
                profile,
                trial.policy,
                history,
                root=trial.root,
                rewrite_reserves=book,
                screen_allocation=source,
                screen_allocation_sha256=digest(source),
                screen_diagnostic=folder,
            )

        draw = select([])["decision"]
        self.assertEqual(draw["action"], "screen")
        self.assertEqual(
            draw["screen_budget"]["settlement"]["diagnostic_ns"],
            helper.link.replay(bundle, folder)["total_charged_ns"],
        )
        receipt = trial.simulate(draw["request"], (0.5,))
        source["leases"].append(funding.close(selected, trial, draw, receipt, start=end))
        winner = select([receipt])
        self.assertEqual(winner["decision"]["action"], "screening_pass")
        screens = screening.example_screen_ledger(
            selected, winner, start_ns=end, receipts=[receipt]
        )
        delta = screens["leases"][-1]["end_ns"]
        main = sections[0]
        for arm in paid.samples._arms(main):
            for g in arm["groups"]:
                g["start_ns"] += delta
                for r in g["requests"]:
                    for k in ("first_ns", "last_ns", "end_ns"):
                        r[k] += delta
                    r["visible_ns"] = [t + delta for t in r["visible_ns"]]
                for rank in g["execution"]["ranks"]:
                    for step in rank["steps"]:
                        step["start_ns"] += delta
                        step["end_ns"] += delta
        kw = dict(
            plan=selected,
            price=price,
            decision=winner,
            screen_ledger=screens,
            limit_ns=winner["decision"]["screen_budget"]["remaining_ns"],
            diagnostic=folder,
            diagnostic_sha256=digest(bundle),
            receipts=[main],
            ledger=closed(paid.example_ledger(selected, [main])),
        )
        m = register(kw, 10**16, diagnostic=self.diag_rows + lease["leases"])
        result = run(kw, m)
        self.assertEqual(result["task"]["lease_count"], 4)
        self.assertEqual(result["task"]["additional_screen_ns"], 0)
        self.assertTrue(result["separation"]["screen_lease_verified"])
        self.assertTrue(result["separation"]["compared_execution_groups"])
        self.assertEqual(
            result["task"]["actual_by_purpose_ns"]["diagnostic"], 126 + (end - 100) * 6
        )
        self.assertEqual(
            result["task"]["charged_by_purpose_ns"]["diagnostic"],
            helper.link.replay(bundle, folder)["total_charged_ns"],
        )
        bad = dict(m, leases=m["leases"][1:])
        with self.assertRaisesRegex(ValueError, "omitted"):
            run(kw, bad)

    def test_combined_report_keeps_raw_diagnostic_status_and_all_widths(self):
        sample = self.diag
        ledger = closed(deepcopy(sample.ledger))
        kw = dict(self.trace, ledger=ledger, receipts=sample.rows)
        m = register(kw, 10**17, diagnostic=self.diag_rows)
        accounting = {k: v for k, v in kw.items() if k not in ("plan", "receipts")}
        report = paid.q.report(
            sample.plan,
            *sample.rows,
            accounting=dict(accounting, task_manifest=m, task_sha256=digest(m)),
        )
        self.assertEqual(report["separation"]["task"]["lease_count"], 3)
        self.assertFalse(report["ready_for_old_best"])
        self.assertEqual([r["batch"] for r in report["fixed_batch_matrix"]], [1, 5, 8, 16])

    def test_release_cannot_substitute_for_review_before_formal_start(self):
        sample = self.diag
        ledger = closed(paid.example_ledger(sample.plan, sample.rows[:1]))
        ledger["leases"][0]["start_ns"] = 40
        kw = dict(self.trace, ledger=ledger, receipts=sample.rows[:1])
        m = register(kw, 10**17, diagnostic=self.diag_rows)
        with self.assertRaisesRegex(ValueError, "precedes diagnostic review"):
            run(kw, m)
