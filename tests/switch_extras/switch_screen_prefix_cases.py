"""Reprice the next query_rewrite comparison using synthetic, already closed leases."""

from copy import deepcopy
import unittest

import switch_rewrite_task_cases as suite
import switch_screen_leases_cases as screening

paid, digest = suite.paid, suite.digest
prefix = paid.rank.prefix
NS = 10**9


def allocation(book, *, cap=10**15, diagnostic=None):
    plan = book["entries"][0]["plan"]
    header = dict(
        schema=prefix.SCHEMA,
        allocation_sha256=digest("one shared allocation"),
        hardware_sha256=plan["arms"]["new_native"]["hardware_sha256"],
        clock_sha256=digest("example clock"),
        limit_ns=cap,
        rewrite_reserves_sha256=digest(book),
        diagnostic_sha256=diagnostic,
    )
    return dict(header=header, leases=[], screen_failures=[])


def close(plan, f, step, raw, *, start=1, extra=0):
    req = step["request"]
    row = paid.rank.evidence.verify(f.case, f.policy, req, raw, set())
    row["screen_usage"] = paid.rank.switch_screen_usage.assess(
        f.case, req, raw, step["ranking"][0]["card_seconds"]
    )
    record = dict(observations=[row], screen_proofs=[paid.budget.separation.identities(raw)])
    lease = screening.example_screen_ledger(plan, record, start_ns=start, receipts=[raw])["leases"][
        0
    ]
    lease["step"] = req["step"]
    if extra:
        amount = row["screen_usage"]["charged_ns"] + extra
        assert amount % lease["devices"] == 0
        lease["end_ns"] = start + amount // lease["devices"]
    return lease


def interrupt(req, start, fee):
    assert fee % 4 == 0
    return dict(
        step=req["step"],
        request_sha256=digest(req),
        reason="timeout",
        start_ns=start,
        end_ns=start + fee // 4,
        devices=4,
        reviewed_ns=start + fee // 4 + 1,
        review_sha256=digest(["review", start]),
        lease_sha256=digest(["lease", start]),
        release_sha256=digest(["release", start]),
        failure_sha256=digest(["timeout", start]),
        sample_proofs=[digest(["failed", start])],
    )


def make(unit):
    f = unit.f
    candidates = []
    chunks = [128, 256, 512, 1024, 2048, 4096]
    for chunk in chunks:
        if chunk == f.case["baseline"]["prefill_chunk"]:
            continue
        p = deepcopy(unit.plan)
        p["arms"]["new_optimized"]["runtime_sha256"] = digest(["runtime", chunk])
        old = p.pop("preflight")
        prof = old["profiles"]
        prof["configs"]["new_optimized"]["prefill_chunk"] = chunk
        p["preflight"] = paid.prep._build(p, prof, old["tokens"], old["manifests"])
        price = paid.example_price(
            p, prefill_tps=dict(new_native=5000, new_optimized=2000 + chunk, old_best=5000)
        )
        candidates.append(dict(plan=p, price=price))
    unit.book = paid.budget.book(candidates)
    f.case["space"]["prefill_chunk"] = chunks
    f.case[paid.budget.PIN] = digest(unit.book)
    f.space = paid.switch_space.enumerate_space(f.case)
    f.policy.update(budget=5, case_sha256=digest(f.case))
    return f


class Repricing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        unit = paid.RewriteBudget
        unit.setUpClass()
        cls.addClassCleanup(unit.doClassCleanups)
        cls.unit = unit()
        cls.unit.setUp()
        cls.addClassCleanup(cls.unit.doCleanups)
        cls.f = make(cls.unit)
        cls.source = allocation(cls.unit.book)
        cls.f.case[prefix.PIN] = digest(cls.source["header"])
        cls.f.policy.update(case_sha256=digest(cls.f.case))
        # Unequal misses distinguish the best adaptive pair from the
        # cheapest terminal plan even with symmetric pair probabilities.
        cls.source, cls.history = cls.build_prefix(((1.15, 1.4), (1.15, 1.15)))

    @classmethod
    def build_prefix(cls, scales):
        source = allocation(cls.unit.book)
        history = []
        start = 1
        for pair in scales:
            step = cls.replay(source, history)["decision"]
            raw = cls.f.simulate(step["request"], pair)
            lease = close(cls.unit.plan, cls.f, step, raw, start=start)
            source["leases"].append(lease)
            history.append(raw)
            start = lease["end_ns"] + 10
        return source, history

    @classmethod
    def replay(cls, source, history=None, **kwargs):
        f = cls.f
        args = dict(screen_allocation=source, screen_allocation_sha256=digest(source))
        args.update(kwargs)
        return paid.rank.plan(
            f.case,
            f.space,
            f.profile,
            f.policy,
            cls.history if history is None else history,
            root=f.root,
            rewrite_reserves=cls.unit.book,
            **args,
        )

    def overpaid(self, fee):
        source = deepcopy(self.source)
        lease = source["leases"][-1]
        floor = self.replay(self.source)["decision"]["screen_budget"]["screen_charges_ns"][-1]
        self.assertEqual((floor + fee) % lease["devices"], 0)
        lease["end_ns"] = lease["start_ns"] + (floor + fee) // lease["devices"]
        return source

    def test_equal_misses_break_the_probability_tie_by_validation_price(self):
        source, history = self.build_prefix([(1.15, 1.3)] * 2)
        decision = self.replay(source, history)["decision"]
        first, second = decision["ranking"][:2]
        self.assertEqual(first["one"], second["one"])
        self.assertEqual(first["two"], second["two"])
        self.assertLess(first["rewrite_reserve"]["total_ns"], second["rewrite_reserve"]["total_ns"])
        self.assertEqual(decision["request"]["treatment"]["prefill_chunk"], 4096)

    def test_gp_reprices_only_the_closed_prefix(self):
        old = self.replay(self.source)
        self.assertEqual(old["decision"]["method"], "two")
        self.assertEqual(old["decision"]["request"]["treatment"]["prefill_chunk"], 2048)
        updated = self.replay(self.overpaid(800000 * NS))
        self.assertEqual(updated["requests"], old["requests"])
        step = updated["decision"]
        self.assertEqual(step["method"], "one")
        self.assertEqual(step["request"]["treatment"]["prefill_chunk"], 4096)
        left = step["screen_budget"]["remaining_ns"]
        self.assertEqual(left, 199825920000000)
        self.assertLess(left, old["decision"]["rewrite_validation"]["total_ns"])
        self.assertLess(step["rewrite_validation"]["total_ns"], left)
        self.assertEqual(
            self.replay(self.overpaid(810000 * NS))["decision"]["action"], "budget_review"
        )

    def test_one_ns_short_at_shared_cap(self):
        f = self.f
        fee = self.replay(self.source)["decision"]["screen_budget"]["screen_charges_ns"][0]
        entry = min(self.unit.book["quotes"].values(), key=lambda q: q["total_ns"])
        for delta, action in [(0, "screen"), (-1, "budget_review")]:
            src = allocation(self.unit.book, cap=entry["total_ns"] + fee + delta)
            case = dict(f.case, screen_allocation_sha256=digest(src["header"]))
            policy = dict(f.policy, case_sha256=digest(case))
            answer = paid.rank.plan(
                case,
                f.space,
                f.profile,
                policy,
                [],
                root=f.root,
                rewrite_reserves=self.unit.book,
                screen_allocation=src,
                screen_allocation_sha256=digest(src),
            )
            self.assertEqual(answer["decision"]["action"], action)

    def test_retry_reprices_before_redraw_and_hands_off_once(self):
        src = deepcopy(self.source)
        before = self.replay(src)["decision"]
        fail = interrupt(before["request"], src["leases"][-1]["end_ns"] + 1, 800000 * NS)
        src["screen_failures"].append(fail)
        blocked = set()
        retry = self.replay(src, _blocked=blocked)["decision"]
        self.assertIn(fail["sample_proofs"][0], blocked)
        self.assertEqual(retry["remaining"], before["remaining"] - 1)
        self.assertNotEqual(before["request"]["candidate"], retry["request"]["candidate"])
        self.assertEqual(retry["request"][prefix.PREFIX], digest(src))
        raw = self.f.simulate(retry["request"])
        src["leases"].append(
            close(self.unit.plan, self.f, retry, raw, start=fail["reviewed_ns"] + 1, extra=1000)
        )
        winner = self.replay(src, self.history + [raw])
        step = winner["decision"]
        self.assertEqual(step["action"], "screening_pass")
        book = self.unit.book
        entry = next(
            e
            for e in book["entries"]
            if digest(e["plan"]) == step["rewrite_validation"]["plan_sha256"]
        )
        ledger = dict(
            schema="switch-screen-leases/v1",
            clock_sha256=src["header"]["clock_sha256"],
            decision_sha256=digest(winner),
            plan_sha256=digest(entry["plan"]),
            leases=src["leases"],
        )
        bill = step["screen_budget"]
        kw = dict(**entry, decision=winner, limit_ns=bill["remaining_ns"])
        with self.assertRaisesRegex(ValueError, "settled screen"):
            paid.budget.account(**kw)
        kw["screen_ledger"] = ledger
        m = suite.register(kw, src["header"]["limit_ns"], interrupted=[fail])
        result = suite.run(kw, m)
        task = result["task"]
        self.assertEqual(task["additional_screen_ns"], 0)
        self.assertEqual(task["available_for_benchmark_ns"], bill["remaining_ns"])
        self.assertEqual(task["charged_ns"], bill["spent_ns"] + 800000 * NS + 1000)
        self.assertEqual(result["outstanding_ns"], step["rewrite_validation"]["total_ns"])
        self.assertEqual(task["charged_by_purpose_ns"]["screen_failure"], 800000 * NS)
        with self.assertRaisesRegex(ValueError, "different allocation"):
            suite.run(kw, dict(m, limit_ns=m["limit_ns"] + 1))
        with self.assertRaisesRegex(ValueError, "changed screen leases"):
            suite.run(
                kw, dict(m, screen_failures=[dict(fail, request_sha256=digest(retry["request"]))])
            )
        bad = deepcopy(kw)
        bad["screen_ledger"]["leases"][-1]["end_ns"] += 1
        with self.assertRaisesRegex(ValueError, "changed screen leases"):
            suite.run(bad, suite.register(bad, m["limit_ns"], interrupted=[fail]))

    def test_failure_identity_review_order_and_trial_count(self):
        source = deepcopy(self.source)
        start = source["leases"][-1]["end_ns"] + 1
        for seq in range(3):
            step = self.replay(source)["decision"]
            bad = interrupt(step["request"], start, 400)
            if seq == 0:
                for k, v in [
                    ("request_sha256", digest("unrelated")),
                    ("reviewed_ns", start + 100),
                    ("sample_proofs", [source["leases"][0]["release_sha256"]]),
                    ("sample_proofs", [source["leases"][0]["activations"][0]["sample_sha256"]]),
                ]:
                    with self.subTest(field=k), self.assertRaises(ValueError):
                        self.replay(dict(source, screen_failures=[dict(bad, **{k: v})]))
            source["screen_failures"].append(bad)
            start = bad["reviewed_ns"] + 1
        self.assertEqual(self.replay(source)["decision"]["action"], "budget_review")
        with self.assertRaisesRegex(ValueError, "no trial permitted"):
            self.replay(dict(source, screen_failures=source["screen_failures"] + [bad]))

    def test_cannot_rebind_earlier_receipt_or_omit_lease(self):
        src = deepcopy(self.source)
        with self.assertRaisesRegex(ValueError, "independently recorded"):
            self.replay(src, screen_allocation_sha256=digest("wrong source"))
        with self.assertRaisesRegex(ValueError, "exactly one closed"):
            self.replay(dict(src, leases=src["leases"][:1]))
        with self.assertRaisesRegex(ValueError, "different screen allocation"):
            self.replay(dict(src, header=dict(src["header"], limit_ns=12345)))
        src["leases"][0]["end_ns"] += 1
        # The nominal floor is unchanged. The earlier, already pinned request still differs.
        with self.assertRaises(ValueError):
            self.replay(src)
