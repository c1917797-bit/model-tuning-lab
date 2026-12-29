"""Real committed workload, private byte vocabulary, tiny weights and synthetic clocks."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import switch_joint_cases as fixtures
import switch_rewrite_metrics_cases as samples
from switch_rewrite_cost_cases import example_price
from switch_rewrite_abort_cases import example_failures
from switch_rewrite_execution_cases import trace
from switch_rewrite_preflight_cases import prepare_test
from switch_rewrite_usage_cases import example_ledger

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_joint as joint
    import switch_joint_rank as rank
    import switch_query_rewrite as q
    import switch_rewrite_budget as budget
    import switch_rewrite_preflight as prep
    import switch_rewrite_execution as engine
    import switch_space
    from switch_trial import digest


def checked_entries(root, chunks=(512, 256)):
    arms, profiles = prepare_test(root)
    for name in arms:
        arms[name]["devices"] = 4
        profiles["configs"][name]["dp"] = 4
    for side in prep.SIDES:
        profiles[side]["hardware"].update(devices=4, tp_group_size=4)
        profiles[side]["baseline"]["dp"] = 4
    base = q.plan(arms, scope="fixture")
    p = prep.prepare(base, profiles, new=root / "new", old=root / "old", verify_weights=True)[
        "preflight"
    ]
    entries = []
    for chunk in chunks:
        plan = deepcopy(base)
        plan["arms"]["new_optimized"]["runtime_sha256"] = digest(["frozen", chunk])
        prof = deepcopy(p["profiles"])
        prof["configs"]["new_optimized"]["prefill_chunk"] = chunk
        plan["preflight"] = prep._build(plan, prof, p["tokens"], p["manifests"])
        entries.append(dict(plan=plan, price=example_price(plan)))
    return entries


def receipts(plan):
    p = plan["preflight"]
    result = []
    for i, (_, part) in enumerate(budget.STEPS):
        kw = dict(control="old_best", prior=result[0]) if i >= 2 else {}
        rec = samples.receipt_for(plan, section=part, **kw)
        for arm in samples._arms(rec):
            name = arm["name"]
            arm["settings_sha256"] = p["settings_sha256"][name]
            ref = p["tokens"][prep.ROLES[name]]["requests"]
            for row in samples._requests(arm):
                meta = ref[row["request_sha256"]]
                row.update({k: meta[k] for k in ("input_tokens", "input_ids_sha256")})
        result.append(rec)
    return result


def traced_fixture(source, *, optimized_chunk=2048):
    """Replay the actual grouped lengths with artificial synchronized rank clocks."""
    plan = deepcopy(source)
    p = plan.pop("preflight")
    for spec in plan["arms"].values():
        spec["execution_schema"] = engine.SCHEMA
    prof = p["profiles"]
    for name, cfg in prof["configs"].items():
        cfg["prefill_chunk"] = optimized_chunk if name == "new_optimized" else 4096
    p = plan["preflight"] = prep._build(plan, prof, p["tokens"], p["manifests"])
    result = receipts(plan)[:2]
    for rec in result:
        for arm in samples._arms(rec):
            cfg = prof["configs"][arm["name"]]
            arm.update(measurement_purpose="benchmark", sample_nonce=arm["sample_sha256"])
            arm["sample_sha256"] = q.metrics.sample_id(
                arm["arm_sha256"], "benchmark", arm["sample_nonce"]
            )
            for index, group in enumerate(arm["groups"]):
                rows = group["requests"]
                work = []
                for d in range(cfg["dp"]):
                    pending = {
                        i: r["input_tokens"] for i, r in enumerate(rows) if i % cfg["dp"] == d
                    }
                    steps = []
                    while pending:
                        step = []
                        for i, count in list(pending.items()):
                            take = min(max(0, count), cfg["prefill_chunk"])
                            emit = int(take >= count)
                            step.append([i, take, 0, emit])
                            pending[i] -= take + emit
                            if pending[i] == -rows[i]["tokens"]:
                                del pending[i]
                        steps.append(step)
                    work.append(steps)
                for row in rows:
                    row["visible_ns"] = [
                        row["first_ns"],
                        (row["first_ns"] + row["last_ns"]) // 2,
                        row["last_ns"],
                    ]
                group["execution"] = trace(
                    rows,
                    work,
                    cfg=cfg,
                    sample=arm["sample_sha256"],
                    activation=arm["activation_sha256"],
                    index=index,
                    start=group["start_ns"] + 1,
                )
    return plan, result


class RewriteBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.entries = checked_entries(cls.root)
        cls.book = budget.book(cls.entries)
        cls.plan = cls.entries[0]["plan"]
        cls.price = cls.entries[0]["price"]
        cls.total = next(iter(cls.book["quotes"].values()))["total_ns"]
        cls.chain = receipts(cls.plan)

    def setUp(self):
        f = self.f = fixtures.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        case = deepcopy(self.plan["preflight"]["profiles"]["new"])
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
        case["space"]["prefill_chunk"] = [128, 256, 512, 1024]
        case["workloads"] = f.case["workloads"]
        case["price"] = dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000)
        case[budget.PIN] = digest(self.book)
        f.case = case
        f.space = switch_space.enumerate_space(case)
        f.policy.update(case_sha256=digest(case))

    def replay(self, history=()):
        f = self.f
        return rank.plan(
            f.case, f.space, f.profile, f.policy, history, root=f.root, rewrite_reserves=self.book
        )

    def test_failure_cost_survives_review_and_later_receipts(self):
        failed = example_failures(self.plan, [], None)
        first = budget.account(self.plan, self.price, self.total, failures=failed)
        self.assertEqual(first["failure_ns"], 400)
        self.assertEqual(first["shortfall_ns"], 400)
        self.assertIn("failure_review", first["reasons"])
        self.assertEqual(first["completed_sections"], 0)
        self.assertEqual(first["next_section"], ["front", "batches"])
        self.assertFalse(first["retry_authorized"])
        checked = example_failures(self.plan, [], None, reviewed=True)
        reviewed = budget.account(
            self.plan,
            self.price,
            self.total,
            failures=checked,
            previous_failures=failed,
            previous_account=first,
        )
        self.assertEqual(reviewed["incremental_paid_ns"], 0)
        self.assertIn("budget", reviewed["reasons"])
        self.assertNotIn("failure_review", reviewed["reasons"])
        part = self.chain[:1]
        ledger = example_ledger(self.plan, part)
        kwargs = dict(receipts=part, ledger=ledger, previous_account=reviewed)
        with self.assertRaisesRegex(ValueError, "lost previous"):
            budget.account(self.plan, self.price, self.total, **kwargs)
        # A separately audited successful retry still owes the failed allocation.
        bill = budget.account(self.plan, self.price, self.total, failures=checked, **kwargs)
        self.assertEqual(bill["paid_ns"], bill["usage"]["total_ns"] + 400)
        self.assertEqual(bill["incremental_paid_ns"], bill["usage"]["total_ns"])
        with self.assertRaisesRegex(ValueError, "different budget"):
            budget.account(self.plan, self.price, self.total + 1, failures=checked, **kwargs)
        with self.assertRaisesRegex(ValueError, "missing cumulative"):
            budget.account(self.plan, self.price, self.total, previous_failures=failed)

    def test_full_fixture_rank_replay_both_sections_never_promotes_to_engine(self):
        plan, (main, tail) = traced_fixture(self.plan)
        out = q.report(plan, main, tail)
        self.assertEqual(out["rows_per_width"], 357)
        self.assertFalse(out["ready_for_old_best"])
        for part in ("primary", "coverage"):
            self.assertTrue(out[part]["rank_steps_checked"])
            for item in out[part]["batches"]:
                diagnosis = item["phase_comparison"]
                self.assertEqual(len(diagnosis["pairs"]), 3)
                self.assertEqual(diagnosis["reprofile"] is None, part == "coverage")
                for arm in item["arms"].values():
                    for run in arm["warmups"] + arm["runs"]:
                        timing = run["execution_timing"]
                        self.assertEqual(timing["traced_groups"], run["groups"])
                        self.assertEqual(timing["wall_ns"], run["measured_ns"])
                        self.assertEqual(
                            sum(r["prefill_tokens"] for r in timing["phases"].values()),
                            run["total_input_tokens"],
                        )
        # A rank participating in the final padded tail cannot be dropped.
        del tail["batches"][-1]["rounds"][-1][-1]["groups"][-1]["execution"]["ranks"][-1]
        with self.assertRaisesRegex(ValueError, "incomplete rank set"):
            q.verify(plan, tail, section="coverage")

    def test_adaptive_scoring_hands_off_the_exact_four_width_pairs(self):
        f = self.f
        chunks = (128, 256, 384, 512)
        entries = checked_entries(f.root, chunks)
        f.case["space"]["prefill_chunk"] = [*chunks, f.case["baseline"]["prefill_chunk"]]
        f.space = switch_space.enumerate_space(f.case)
        self.book = budget.book(entries)
        f.case[budget.PIN] = digest(self.book)
        f.policy.update(case_sha256=digest(f.case), adaptive_gp=True, budget=4)
        history = []
        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
            for _ in range(2):
                request = self.replay(history)["decision"]["request"]
                history.append(f.simulate(request, (1.05, 1.07)))
            step = self.replay(history)["decision"]
            self.assertTrue(step["adaptive_gp"])
            self.assertEqual(step["method"], "two")
            reserved = step["rewrite_validation"]
            self.assertEqual(digest(reserved), step["request"]["rewrite_reserve_sha256"])
            result = self.replay(history + [f.simulate(step["request"])])
        self.assertEqual(result["decision"]["action"], "screening_pass")
        entry = next(e for e in entries if digest(e["plan"]) == reserved["plan_sha256"])
        bill = budget.account(
            **entry, limit_ns=result["decision"]["screen_budget"]["remaining_ns"], decision=result
        )
        self.assertEqual(bill["quote"]["counts"]["scheduled_requests"], 23120)
        self.assertEqual(bill["quote"]["counts"]["padding"], 272)
        self.assertFalse(bill["eligible_for_review"])
        for main, tail, width in zip(
            entry["plan"]["batches"], entry["plan"]["coverage"], (1, 5, 8, 16)
        ):
            self.assertEqual((main["batch"], tail["batch"]), (width, width))
            self.assertEqual(len(main["groups"]) * width, 320)
            self.assertEqual(len(tail["groups"]) * width - tail["padding"], 37)

    def test_paid_screen_hands_off_one_matching_plan(self):
        start = self.replay()["decision"]
        self.assertEqual(start["action"], "screen")
        self.assertEqual(len(start["ranking"]), 2)
        self.assertIn(["missing fixed-batch reservation"], start["held"].values())
        self.assertEqual(
            digest(start["rewrite_validation"]), start["request"]["rewrite_reserve_sha256"]
        )
        result = self.replay([self.f.simulate(start["request"])])
        self.assertEqual(result["decision"]["action"], "screening_pass")
        left = result["decision"]["screen_budget"]["remaining_ns"]
        self.assertLess(left, self.f.case["price"]["card_seconds"] * 10**9)
        plans = {digest(e["plan"]): e for e in self.entries}
        entry = plans.pop(start["rewrite_validation"]["plan_sha256"])
        bill = budget.account(**entry, limit_ns=left, decision=result)
        self.assertEqual(bill["decision_sha256"], digest(result))
        self.assertEqual(bill["reasons"], ["diagnostic_only"])
        for bad, amount in [(entry, left + 1), (next(iter(plans.values())), left)]:
            with self.assertRaisesRegex(ValueError, "handoff"):
                budget.account(**bad, limit_ns=amount, decision=result)

    def test_unpriced_or_edited_plan_never_screens(self):
        f = self.f
        with self.assertRaisesRegex(ValueError, "reservation"):
            f.plan()
        f.case["price"]["card_seconds"] = self.total / 10**9
        f.policy["case_sha256"] = digest(f.case)
        self.assertEqual(self.replay()["decision"]["action"], "budget_review")
        edited = deepcopy(self.book)
        next(iter(edited["quotes"].values()))["total_ns"] = 1
        f.case[budget.PIN] = digest(edited)
        f.policy["case_sha256"] = digest(f.case)
        with self.assertRaisesRegex(ValueError, "prices or code"):
            rank.plan(f.case, f.space, f.profile, f.policy, root=f.root, rewrite_reserves=edited)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            budget.book([self.entries[0]] * 2)
        mismatch = deepcopy(self.entries)
        mismatch[1]["price"]["arms"]["new_native"]["batches"][0]["decode_tps"] += 1
        with self.assertRaisesRegex(ValueError, "different controls"):
            budget.book(mismatch)

    def test_four_parts_account_for_prefix_once_and_stop_on_shortfall(self):
        prev = None
        for n in range(5):
            part = self.chain[:n]
            ledger = example_ledger(self.plan, part) if n else None
            kw = dict(receipts=part, ledger=ledger, previous=prev)
            bill = budget.account(self.plan, self.price, self.total, **kw)
            self.assertEqual(bill["planned_prefix_ns"] + bill["outstanding_ns"], self.total)
            self.assertEqual(bill["paid_ns"], bill["usage"]["total_ns"] if n else 0)
            self.assertEqual(bill["next_section"], list(budget.STEPS[n]) if n < 4 else None)
            self.assertEqual(bill["reasons"], ["diagnostic_only"])
            self.assertFalse(bill["eligible_for_review"])
            if n == 1:
                cut = bill["paid_ns"] + bill["outstanding_ns"] - 1
                low = budget.account(self.plan, self.price, cut, **kw)
                self.assertEqual(low["shortfall_ns"], 1)
                self.assertIn("budget", low["reasons"])
            prev = ledger
        self.assertEqual(bill["quote"]["counts"]["scheduled_requests"], 23120)
        self.assertEqual(bill["quote"]["counts"]["padding"], 272)
        self.assertEqual(bill["outstanding_ns"], 0)

    def test_latency_regression_does_not_skip_the_37_rows_or_admit_old_best(self):
        chain = deepcopy(self.chain[:2])
        for arm in samples._arms(chain[0], "new_native"):
            for group in arm["groups"]:
                for row in group["requests"]:
                    row["first_ns"] = group["start_ns"] + 1000000
        for n in (1, 2):
            part = chain[:n]
            bill = budget.account(
                self.plan,
                self.price,
                self.total,
                receipts=part,
                ledger=example_ledger(self.plan, part),
            )
            self.assertFalse(bill["primary_gate"])
            self.assertEqual("front_failed" in bill["reasons"], n == 2)
            self.assertEqual(bill["completed_sections"], n)
            self.assertGreater(bill["paid_ns"], 0)
        self.assertFalse(bill["eligible_for_review"])

    def test_reject_omitted_coverage_and_never_activate_diagnostic(self):
        activate = Mock()
        with self.assertRaisesRegex(ValueError, "no affordable"):
            budget.collect_next(self.plan, self.price, self.total, activate)
        activate.assert_not_called()
        bad = self.chain[::2]
        with self.assertRaises(ValueError):
            budget.account(
                self.plan,
                self.price,
                self.total,
                receipts=bad,
                ledger=example_ledger(self.plan, bad),
            )

    def test_cli_reprices_and_replays_joint_case(self):
        d = self.f.root

        def put(name, obj):
            path = d / name
            path.write_text(json.dumps(obj), encoding="utf-8")
            return str(path)

        plan = put("checked.json", self.plan)
        price = put("price.json", self.price)
        book = d / "private.json"
        report = d / "bill.json"
        out = d / "replay"
        with redirect_stdout(StringIO()):
            failures = put("failures.json", example_failures(self.plan, [], None))
            lost = d / "lost.json"
            joint.main(
                [
                    "rewrite",
                    "budget",
                    plan,
                    price,
                    "--limit-ns",
                    str(self.total),
                    "--failures",
                    failures,
                    "--out",
                    str(lost),
                ]
            )
            self.assertEqual(q._load(lost)["shortfall_ns"], 400)
            joint.main(["rewrite", "reserves", "--entry", plan, price, "--out", str(book)])
            joint.main(
                [
                    "rewrite",
                    "budget",
                    plan,
                    price,
                    "--limit-ns",
                    str(self.total - 1),
                    "--out",
                    str(report),
                ]
            )
            case = dict(self.f.case, rewrite_reserves_sha256=digest(q._load(book)))
            args = [
                "plan",
                put("case.json", case),
                str(joint.EXAMPLES / "communication"),
                "--rewrite-reserves",
                str(book),
            ]
            joint.main(args + ["--out", str(out)])
            joint.main(args + ["--replay", str(out)])
        self.assertEqual(q._load(report)["shortfall_ns"], 1)
        result = q._load(out / "report.json")
        self.assertEqual(result["rewrite_validation"]["total_ns"], self.total)
        self.assertTrue(result["screen_budget"]["rewrite_reserved"])
        self.assertNotIn("input_ids_sha256", json.dumps(result))
