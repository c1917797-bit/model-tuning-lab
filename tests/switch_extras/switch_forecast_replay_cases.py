"""Audit repeated numerical work using CPU-only receipts, never service timings."""

from copy import deepcopy
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import switch_adaptive_replay_cases as scheduled
import switch_joint_cases as fx
import switch_screen_reprofile_cases as paired

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_adaptive_gp as adaptive

rank, joint, digest = fx.rank, fx.joint, fx.digest


def sequence(adaptive_gp, shared, count):
    """Two cold observations followed by priced decisions on overlapping prefixes."""
    f = fx.Decisions()
    f.setUp()
    try:
        f.case["evidence"] = {}
        f.case["space"] = {name: [v] for name, v in f.case["baseline"].items()}
        f.case["space"]["prefill_chunk"] = sorted(
            {
                *range(128, 128 + 64 * (count + 1), 64),
                f.case["baseline"]["prefill_chunk"],
                4096,
            }
        )
        f.case["price"] = dict(card_seconds=2000, prefill_tps=1000, decode_tps=250, setup_s=1)
        f.space = fx.switch_space.enumerate_space(f.case)
        f.policy.update(
            case_sha256=digest(f.case),
            full_lookahead=True,
            budget=5,
            adaptive_gp=adaptive_gp,
            objective=rank.EFFICIENCY,
            gp_calibration=True,
        )
        history, results = [], []
        opts = {"_forecasts": rank.ForecastReplay()} if shared else {}

        def check():
            result = rank.plan(f.case, f.space, f.profile, f.policy, history, root=f.root, **opts)
            results.append(digest(result))
            return result["decision"]

        module = adaptive if adaptive_gp else rank
        with patch.object(module, "search", wraps=module.search) as solve:
            start = perf_counter()
            for scale in (1.15, 1.02, 1.29, 1.21):
                step = check()
                if len(history) == 2 and step["lookahead_graph"]["candidates"] != count:
                    raise AssertionError("different candidate count")
                history.append(f.simulate(step["request"], (scale, scale)))
            check()
            check()
            elapsed = perf_counter() - start
        return solve.call_count, digest(results), elapsed
    finally:
        f.doCleanups()


def measure():
    with patch.object(sys, "path", [SCRIPTS, *sys.path]):
        for solver in (False, True):
            times = {False: [], True: []}
            previous = None
            for order in ((False, True), (True, False), (False, True)):
                for reuse in order:
                    calls, checksum, wall = sequence(solver, reuse, 13)
                    if calls != (3 if reuse else 9) or (previous and previous != checksum):
                        raise AssertionError("different solve count or replay")
                    previous = checksum
                    times[reuse].append(wall)
            print(
                "adaptive" if solver else "legacy",
                previous,
                "fresh",
                median(times[False]),
                "shared",
                median(times[True]),
            )


class ForecastTests(unittest.TestCase):
    def setUp(self):
        paths = patch.object(sys, "path", [SCRIPTS, *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        self.memo = rank.ForecastReplay()

    def test_six_verified_prefixes_equal_with_or_without_reuse(self):
        for solver in (False, True):
            with self.subTest(solver=solver):
                fresh = sequence(solver, False, 4)
                shared = sequence(solver, True, 4)
                self.assertEqual((fresh[0], shared[0]), (9, 3))
                self.assertEqual(fresh[1], shared[1])

    def test_changed_margins_solver_mask_order_quotes_and_design_are_distinct(self):
        memo = self.memo
        x, y, q = [[-1.0], [1.0]], [[0.1], [-0.1]], [[0.4], [0.6]]
        rows = [dict(candidate=k, card_seconds=1.0) for k in ("a", "b")]
        params = dict(successors=[[False, True], [True, False]], card_seconds=[1.0, 1.0])
        case = dict(price=dict(card_seconds=100))
        budget = rank.switch_screen_budget.Budget(case, {}, [])

        def call(solver=rank.search, scope="base", batch=rows, prices=budget, **kwargs):
            return memo._score(solver, scope, batch, prices, x, y, q, dict(params, **kwargs))

        expected = deepcopy(call())
        corrupt = call()
        corrupt[0]["margins"][0] = 1e10
        self.assertEqual(call(), expected)
        self.assertEqual((memo.misses, memo.hits), (1, 2))
        call(scope="another context")
        call(batch=rows[::-1])
        call(successors=[[False, False], [True, False]])
        call(seed=31)
        call(seed=53, draws=256)
        call(solver=adaptive.search)
        call(solver=adaptive.search, refinement=True)
        y[0][0] = 0.2
        call()
        self.assertEqual((memo.misses, memo.hits), (9, 2))
        # Two exact validation fees yield the same binary64 display value.
        budget.reserved = True
        for row in rows:
            row["rewrite_reserve"] = dict(total_ns=10**18)
        call(pass_costs=[1e9, 1e9])
        rows[0]["rewrite_reserve"]["total_ns"] += 1
        self.assertEqual(budget.terminal(rows[0]) / 10**9, 1e9)
        call(pass_costs=[1e9, 1e9])
        self.assertEqual((memo.misses, memo.hits), (11, 2))

    def test_cache_is_bounded_and_exceptions_do_not_publish(self):
        memo = self.memo
        count = 0

        def solver(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 1:
                raise ValueError("solver failed")
            return [{"raw_gp": {"sd": [0.25]}}]

        def call(i):
            return memo._score(
                solver, "fixed", [dict(candidate="only")], None, [], [], [], dict(seed=i)
            )

        with self.assertRaisesRegex(ValueError, "solver failed"):
            call(0)
        self.assertEqual(memo.size, 0)
        for i in range(128):
            call(i)
        call(0)[0]["raw_gp"]["sd"].clear()
        call(128)
        self.assertEqual(call(0)[0]["raw_gp"]["sd"], [0.25])
        call(1)
        self.assertEqual((count, memo.hits, memo.size), (131, 2, 128))

    def test_calibrated_replay_is_detached_and_frozen_on_last_miss(self):
        unit = scheduled.AdaptiveReplay()
        unit.setUp()
        self.addCleanup(unit.doCleanups)
        f = unit.f
        f.policy.update(budget=9, gp_calibration=True, full_lookahead=True)
        f.case["price"]["card_seconds"] = 5000
        unit.configure(range(128, 1281, 128))
        history = []

        def replay():
            return rank.plan(
                f.case, f.space, f.profile, f.policy, history, root=f.root, _forecasts=self.memo
            )

        for s in (1.01, 1.25, 1.02, 1.24, 1.03, 1.23, 1.04):
            req = replay()["decision"]["request"]
            history.append(f.simulate(req, (s, s)))
        prior = replay()
        state = deepcopy(prior["decision"]["gp_calibration"])
        self.assertTrue(state["active"])
        expected = digest(prior)
        best = prior["decision"]["ranking"][0]
        best["raw_gp"]["margins"][0] = 100.0
        best["predicted_margins"][1] = -200.0
        self.assertEqual(digest(replay()), expected)
        history.append(unit.miss(prior, scheduled.CONTINUE))
        result = replay()
        self.assertEqual(result["decision"]["gp_calibration"], state)
        self.assertEqual(result["decision"]["conditional_on_step"], 7)
        self.assertEqual(digest(result), digest(f.plan(history)))
        self.assertGreater(self.memo.hits, 0)

    def test_trial_revalidates_all_receipts_but_reuses_verified_forecasts(self):
        f = fx.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        unit = paired.FundedTrial()
        unit.f = f
        unit.events = []
        callbacks = paired.entry.Entry()
        callbacks.f = f
        before = f.root / "before"
        f.profile = joint.switch_reprofile.collect(
            before,
            run_id="before",
            identity_sha256=f.policy["runtime_sha256"],
            treatment_sha256=digest(f.case["baseline"]),
            expected_ranks=4,
            step=unit.step,
            capture=unit.capture,
            warmup=1,
            prefill=1,
            decode=2,
        )["profile"]
        f.case["space"] = {k: [v] for k, v in f.case["baseline"].items()}
        f.case["space"]["prefill_chunk"] = [128, 192, 256, 512, 1024, 2048, 4096]
        f.space = fx.switch_space.enumerate_space(f.case)
        f.policy.update(
            case_sha256=digest(f.case),
            profile_sha256=f.profile["evidence_sha256"],
            budget=4,
            full_lookahead=True,
            adaptive_gp=True,
            gp_calibration=True,
        )
        history = []
        for scale in (1.13, 1.21):
            req = f.plan(history)["decision"]["request"]
            history.append(f.simulate(req, (scale, scale)))
        out = f.root / "trial"
        with (
            patch.object(adaptive, "search", wraps=adaptive.search) as solve,
            patch.object(joint.evidence, "verify", wraps=joint.evidence.verify) as verify,
        ):
            result = joint.trial(
                f.case,
                f.policy,
                f.profile,
                before,
                out,
                history=history,
                references=f.ref,
                activate=callbacks.activate,
                stream=callbacks.stream,
                profile_step=unit.step,
                profile_capture=unit.capture,
                profile_activation=unit.activation,
                run_id="after",
                root=f.root,
                max_requests=32,
            )
        self.assertEqual([len(c.args[0]) for c in solve.call_args_list], [2, 3])
        self.assertGreaterEqual(verify.call_count, 8)
        self.assertTrue(result["comparison"]["shifted"])
        self.assertEqual(unit.events, ["activated", "released"])
        fresh = f.plan([*history, joint.load(out / "paired.json")])
        self.assertEqual(digest({k: result[k] for k in fresh}), digest(fresh))
        self.assertFalse(result["device_requested"] or result["deployment_permitted"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        measure()
    else:
        unittest.main()
