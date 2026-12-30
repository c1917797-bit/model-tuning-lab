"""Private journal state machine and independent full fixture replay, never engine evidence."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_cycle_quality_cases as scoring
import switch_rewrite_engine_cases as adapters
import switch_rewrite_history_fixtures as history

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_large_cycle as cycle

digest = cycle.digest


class Private(unittest.TestCase):
    def setUp(self):
        env = patch.object(sys, "path", [SCRIPTS, *sys.path])
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Sections(Private):
    """Reduce schedule size only. Keep authorization, dispatch, lifecycle and capture."""

    def setUp(self):
        super().setUp()
        fx = self.fx = adapters.EngineAdapter()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        payload = dict(plan=fx.plan, price={}, limit_ns=12345, decision={})
        review = dict(old={}, old_best=dict(evidence_sha256=digest("old best")))
        job = dict(
            source="fixture-a",
            target="fixture-b",
            case={},
            catalog={},
            review=review,
            review_sha256=digest(review),
            tuning=dict(receipts=[{}]),
        )
        self.kw = dict(
            job=job,
            initial=dict(
                task_manifest=dict(n=0),
                task_sha256=digest(dict(n=0)),
                screen_ledger={"fixture": True},
            ),
            factory=fx.factory,
            audit=fx.logs.append,
            authorize=digest,
            settle=self.settle,
        )
        self.settlements = []
        self.veto = False
        self.service = {}
        for obj, name, func in [
            (cycle.dispatch, "replay", lambda *a, **k: deepcopy(payload)),
            (cycle.budget, "account", self.account),
            (cycle.budget.workload, "collect", self.groups),
            (cycle.evidence.metrics, "assess", self.measurements),
        ]:
            p = patch.object(obj, name, side_effect=func)
            p.start()
            self.addCleanup(p.stop)

    def account(self, plan, price, limit_ns, *, receipts=(), task_manifest, task_sha256, **kw):
        n = len(receipts)
        if task_manifest != {"n": n} or digest(task_manifest) != task_sha256:
            raise ValueError("unclosed task")
        if n:
            self.assertEqual(kw["ledger"], list(map(digest, receipts)))
            self.assertEqual(kw["previous_account"]["completed_sections"], n - 1)
            if n > 1:
                self.assertEqual(kw["previous"], kw["ledger"][:-1])
        if "_admission" in kw:
            kw["_admission"]["not_before_ns"] = 0
        return dict(
            eligible_for_review=n < 4,
            completed_sections=n,
            task=dict(n=n),
            separation=dict(unbound_benchmark_releases=0),
            reasons=[],
            next_section=list(cycle.budget.STEPS[n]) if n < 4 else None,
            plan_sha256=digest(plan),
            decision_sha256=digest(kw["decision"]),
            **(self.service if n == 4 else {}),
        )

    def groups(self, plan, activate, **inputs):
        names = ["old_best" if inputs.get("prior") else "new_native", "new_optimized"]
        rows = [
            adapters.capture._arm(
                plan, name, [list(self.fx.texts)], self.fx.texts, activate, set(), 10**9
            )
            for name in names
        ]
        return dict(section=inputs["section"], batches=[dict(batch=5, rounds=[rows])])

    def settle(self, request):
        self.assertEqual(len(request["activations"]), 2)
        self.settlements.append(request["idempotency_key"])
        n = request["previous"]["task_manifest"]["n"] + 1
        self.assertEqual(list(cycle.budget.STEPS[n - 1]), request["section"])
        return dict(
            ledger=request["receipts_sha256"],
            task_manifest=dict(n=n),
            task_sha256=digest(dict(n=n)),
        )

    def measurements(self, plan, receipts, accounting):
        if plan is None:
            return dict(passed=False)
        self.assertEqual(accounting["ledger"], list(map(digest, receipts)))
        return dict(
            passed=len(receipts) == 4 and not self.veto,
            veto=self.veto,
            status="regression"
            if self.veto
            else "needs_old_best"
            if len(receipts) == 2
            else "passed",
            observation={},
        )

    def execute(self, **changes):
        return cycle.run(self.root, **dict(self.kw, **changes))

    def require_concurrent(self):
        import switch_rewrite_concurrent as concurrent

        plan = self.fx.plan
        plan["repeats"] = 1
        plan["preflight"]["profiles"]["new"]["concurrent_validation"] = dict(
            aliases={}, session_s=3, cleanup_s=1, timeout_s=2
        )
        # Only the small in-memory corpus is substituted. Recompute the real commitment.
        approval = patch.object(concurrent, "review", return_value=dict(session_s=3))
        approval.start()
        self.addCleanup(approval.stop)
        self.service = concurrent.commitment(plan)

    def test_service_hold_after_four_sections_blocks_all_quality_inputs_and_replay(self):
        self.require_concurrent()
        with patch.object(cycle, "_quality", side_effect=self.fail):
            self.assertEqual(self.execute(max_sections=3)["status"], "paused")
            done = self.execute(quality_request={"passed": True}, quality_activate=self.fail)
            self.assertEqual((done["status"], done["completed_sections"]), ("need_concurrent", 4))
            self.assertEqual(len(done["evidence"]["receipts"]), 4)
            for name in ("quality", "freeze_quality"):
                replay = self.execute(
                    max_sections=0, expected_sha256=done["progress_sha256"], **{name: {}}
                )
                self.assertEqual(replay, done)
            self.assertEqual(len(self.settlements), 4)
            self.service["concurrent_reserve_ns"] -= 1
            with self.assertRaisesRegex(ValueError, "concurrent"):
                self.execute(max_sections=0)

    def test_four_sections_are_replayed_without_side_effects(self):
        first = self.execute(max_sections=1)
        self.assertEqual((first["status"], first["completed_sections"]), ("paused", 1))
        done = self.execute(expected_sha256=first["progress_sha256"])
        self.assertEqual((done["status"], done["completed_sections"]), ("need_quality", 4))
        self.assertEqual(done["evidence"]["accounting"]["task_manifest"], dict(n=4))
        self.assertEqual(done["evidence"]["schema"], cycle.evidence.SCHEMA)
        self.assertEqual(len(done["evidence"]["receipts"]), 4)
        self.assertEqual(
            self.execute(max_sections=0, expected_sha256=done["progress_sha256"]), done
        )
        self.assertEqual(len(self.fx.logs), 8)
        self.assertEqual(len(set(self.settlements)), 4)
        with self.assertRaisesRegex(ValueError, "head"):
            self.execute(expected_sha256=first["progress_sha256"])

    def test_pending_settlement_retries_only_idempotent_source(self):
        def partial(req):
            return dict(self.settle(req), task_sha256=digest("wrong pin"))

        one = self.execute(settle=partial)
        self.assertEqual(one["status"], "settlement_pending")
        self.assertEqual(self.execute(max_sections=0), one)
        done = self.execute()
        self.assertEqual(done["completed_sections"], 4)
        self.assertEqual(self.settlements[0], self.settlements[1])
        self.assertEqual(len(self.fx.logs), 8)

    def test_performance_veto_stops_before_old_best_and_quality(self):
        self.veto = True
        for _ in range(2):
            result = self.execute(quality_request={}, quality_activate=self.fail)
            self.assertEqual(result["status"], "performance_veto")
            self.assertEqual(len(result["evidence"]["receipts"]), 2)
        self.assertEqual(len(self.fx.logs), 4)

    def test_no_activation_before_authorization_no_retry_after_start(self):
        self.assertEqual(self.execute(authorize=lambda req: None)["status"], "blocked")
        self.assertEqual(self.execute(max_sections=0)["status"], "blocked")
        self.assertEqual(self.fx.handles, [])

        def broken(*args):
            raise RuntimeError("private message")

        self.assertEqual(self.execute(factory=broken)["status"], "interrupted")
        self.assertEqual(self.execute()["status"], "interrupted")
        self.assertEqual(self.fx.handles, [])
        self.assertFalse(any("private message" in p.read_text() for p in self.root.iterdir()))

    def test_failed_audit_retains_lifecycle_but_cannot_dispatch_again(self):
        self.assertEqual(self.execute(audit=lambda event: 1 / 0)["status"], "interrupted")
        self.assertEqual(self.execute()["status"], "interrupted")
        self.assertEqual(len(self.fx.handles), 1)
        self.assertEqual(self.fx.handles[0].log[-1], "release")
        self.assertEqual(self.settlements, [])

    def test_changed_request_or_any_intermediate_activation_rejected(self):
        self.execute(max_sections=1)
        with self.assertRaisesRegex(ValueError, "changed cycle inputs"):
            self.execute(job=dict(self.kw["job"], case=dict(drift=True)))
        path = self.root / "00000002.json"
        row = json.loads(path.read_bytes())
        self.assertEqual(row["kind"], "activation")
        row["value"]["completed"] = False
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "changed cycle evidence"):
            self.execute()
        self.assertEqual(len(self.fx.logs), 2)


class RealChecks(Private):
    def test_four_original_fixture_prefixes_and_quality_cannot_promote(self):
        plan, receipts, accounting = history.build(self.root, regression=False)
        limit = accounting["limit_ns"]
        payload = dict(plan=plan, price=accounting["price"], limit_ns=limit)
        manifest = history.tasks.register(payload, limit)
        initial = state = dict(
            task_manifest=manifest, task_sha256=digest(manifest), screen_ledger=None
        )
        bill = cycle.budget.account(**payload, **state)
        for n in range(1, 5):
            ledger = history.tasks.closed(history.paid.example_ledger(plan, receipts[:n]))
            manifest = history.tasks.register(dict(payload, ledger=ledger), limit)
            closed = dict(ledger=ledger, task_manifest=manifest, task_sha256=digest(manifest))
            if n == 2:
                changed = deepcopy(ledger)
                changed["leases"][0]["release_sha256"] = digest("different release")
                with self.assertRaises(ValueError):
                    cycle._advance(payload, receipts[:n], state, bill, dict(closed, ledger=changed))
            state, bill = cycle._advance(payload, receipts[:n], state, bill, closed)
            self.assertEqual(bill["completed_sections"], n)
        perf = cycle.evidence.metrics.assess(
            plan, receipts, dict(state, price=payload["price"], limit_ns=limit)
        )
        self.assertEqual(perf["status"], "diagnostic_only")
        with patch.object(cycle.dispatch, "replay", return_value=payload):
            with self.assertRaisesRegex(ValueError, "engine inputs"):
                cycle.run(self.root / "untrusted", job={}, initial=initial)
        # Exercise only the isolated quality subroutine with private test labels.
        engine = scoring.Fixture(perf["observation"])
        spec, paths = scoring.fx.inputs(self.root)
        request = dict(spec=spec, paths=paths)
        result = dict(plan=plan, performance=perf, evidence={}, status="need_quality")
        log = cycle._Log(self.root / "private", {}, None, True)
        cycle._quality(log, result, None, None, {}, engine.activate, True)
        self.assertEqual(result["quality"]["reason"], "missing_labels")
        cycle._quality(log, result, None, None, request, engine.activate, True)
        self.assertEqual(engine.calls, [])
        request["contract_sha256"] = result["quality_contract_sha256"]
        result["evidence"] = {}
        cycle._quality(log, result, None, None, request, engine.activate, True)
        self.assertFalse(result["quality"]["passed"])
        self.assertEqual(len(engine.calls), 27)
        original = result["evidence"]
        result["evidence"] = {}
        replay = cycle._Log(self.root / "private", {}, log.pin, False)
        cycle._quality(replay, result, None, None, None, self.fail, False)
        self.assertEqual(result["evidence"], original)
        self.assertEqual(len(engine.calls), 27)


if __name__ == "__main__":
    unittest.main()
