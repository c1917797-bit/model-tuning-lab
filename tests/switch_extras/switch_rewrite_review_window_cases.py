"""Cross-purpose time checks at the task boundary. Synthetic clocks, no corpus or device."""

import unittest

from switch_rewrite_task_cases import budget, digest, register, screening

task = budget.task
separation = budget.separation


def _screen(plan):
    """One unbound, paired screen with a warmup and three measured rounds."""
    cfg = dict(dp=1, tp=1, pp=1)
    request = dict(step=0, previous=[], candidate=digest(cfg), control=cfg, treatment=cfg)
    proofs = [[digest(["sample", i]), {"0": digest(["rank", i])}] for i in range(8)]
    side = dict(cards=1, activations=4, observed_floor_ns=4, warmup_floor_ns=1)
    row = dict(
        scope="offline",
        cells=[{}],
        candidate=digest(cfg),
        request_sha256=digest(request),
        screen_usage=dict(
            schema="switch-screen-usage/v1",
            by_arm=dict(control=side, treatment=side),
            charged_ns=8,
            quoted_ns=8,
            observed_floor_ns=8,
            declared_overhead_ns=0,
        ),
        screening_pass=True,
        hard_failures=[],
        evidence=digest(proofs),
        content_sha256=digest("content"),
    )
    return dict(
        scope="offline",
        observations=[row],
        decision=dict(
            action="screening_pass",
            screen_budget=dict(screen_charges_ns=[8], spent_ns=8, rewrite_reserved=True),
            rewrite_validation=dict(plan_sha256=digest(plan)),
        ),
        requests=[request],
        screen_proofs=[proofs],
        verified_ids=sorted(value for sid, ranks in proofs for value in (sid, ranks["0"])),
    )


def reconcile(start, *, interruption=None, completed=False):
    """Exercise the real screen verifier against the in-memory output of diagnostic replay."""
    hardware = digest("hardware")
    plan = dict(scope="fixture", arms={"new_native": {"hardware_sha256": hardware}})
    decision = _screen(plan)
    screens = screening.example_screen_ledger(plan, decision, start_ns=start)
    profile = separation.Executions()

    def incident(begin, end, at):
        lease = dict(
            devices=1,
            lease_sha256=digest(["diagnostic", begin]),
            release_sha256=digest(["release", end]),
            hardware_sha256=hardware,
            clock_sha256=screens["clock_sha256"],
            start_ns=begin,
            end_ns=end,
        )
        review = None if at is None else dict(review_sha256=digest(["review", at]), reviewed_ns=at)
        profile.incident([], {"leases": [lease]}, review)

    incident(50, 70, 100)
    if completed:
        # A successful retry has no top-level reviewed_ns. Both earlier waits still matter.
        incident(140, 160, 170)
        incident(220, 240, None)
    used = sum(row["end_ns"] - row["start_ns"] for row in profile.leases)
    inventory = dict(
        screens=separation.screen(decision),
        profile=profile,
        formal=separation.Executions(),
        diagnostic=dict(
            actual_ns=used,
            charged_ns=used,
            limit_ns=800,
            prefix_deficit_ns=0,
            pending_review=False,
            reviewed_ns=None if completed else 100,
        ),
    )
    failures = []
    if interruption is not None:
        failures.append(
            dict(
                step=0,
                request_sha256=digest(decision["requests"][0]),
                start_ns=interruption,
                end_ns=interruption + 3,
                devices=1,
                reason="timeout",
                reviewed_ns=interruption + 4,
                review_sha256=digest("screen review"),
                lease_sha256=digest("interruption"),
                release_sha256=digest("interrupted release"),
                failure_sha256=digest("failed screen"),
                sample_proofs=[],
            )
        )
    args = dict(
        plan=plan,
        price={},
        decision=decision,
        screen_ledger=screens,
        limit_ns=500,
        diagnostic_sha256=digest(["profile", completed]),
    )
    m = register(args, 1000, interrupted=failures, diagnostic=profile.leases)
    bill = dict(
        price_sha256=m["price_sha256"],
        limit_ns=args["limit_ns"],
        decision_sha256=digest(decision),
        separation=dict(diagnostic_sha256=args["diagnostic_sha256"]),
        usage=None,
        failures=None,
        completed_ns=0,
        failure_ns=0,
        paid_ns=0,
        outstanding_ns=1,
    )
    return task.reconcile(
        plan,
        bill,
        [1],
        inventory,
        task_manifest=m,
        task_sha256=digest(m),
        screen_ledger=screens,
        decision=decision,
        ledger=None,
        failures=None,
        previous_account=None,
        blocked=None,
    )


class ReviewWindow(unittest.TestCase):
    def test_release_and_review_endpoints_both_block_unbound_screen(self):
        for start in (70, 80, 100):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "diagnostic review"):
                reconcile(start)

    def test_independent_screen_can_precede_diagnostic_or_follow_review_without_extra_cost(self):
        early, late = reconcile(10), reconcile(101)
        self.assertEqual(early["reasons"], [])
        self.assertEqual(late["reasons"], [])
        self.assertEqual(early["charged_ns"], late["charged_ns"])
        self.assertEqual(early["charged_by_purpose_ns"]["diagnostic"], 20)

    def test_interrupted_screen_must_also_wait_even_if_retry_was_later(self):
        for start in (70, 100):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "diagnostic review"):
                reconcile(120, interruption=start)
        for start in (10, 101):
            with self.subTest(start=start):
                result = reconcile(120, interruption=start)
                self.assertEqual(result["charged_by_purpose_ns"]["screen_failure"], 3)

    def test_completed_diagnostic_preserves_every_previous_failure_window(self):
        for start in (80, 170):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "diagnostic review"):
                reconcile(start, completed=True)
            with self.subTest(interruption=start):
                with self.assertRaisesRegex(ValueError, "diagnostic review"):
                    reconcile(250, interruption=start, completed=True)
        for start in (10, 101, 171, 240):
            with self.subTest(start=start):
                result = reconcile(start, completed=True)
                self.assertEqual(result["reasons"], [])
                self.assertEqual(result["charged_by_purpose_ns"]["diagnostic"], 60)


if __name__ == "__main__":
    unittest.main()
