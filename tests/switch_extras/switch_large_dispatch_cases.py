"""Tiny local files, synthetic screening data and inert adapter boundaries only."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import switch_joint_cases as fx
from switch_rewrite_preflight_cases import prepare_test
from switch_rewrite_task_cases import register

with patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path]):
    import switch_arch
    import switch_checkpoint as checkpoint
    import switch_large_dispatch as dispatch
    from switch_trial import digest


class LargeDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prefix = patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path])
        prefix.start()
        cls.addClassCleanup(prefix.stop)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        lab = cls.lab = fx.Decisions()
        lab.setUp()
        cls.addClassCleanup(lab.doCleanups)
        arms, profiles = prepare_test(root)
        refs = {}
        for side, role in (("source", "old"), ("target", "new")):
            profile = profiles[role]
            profile.pop("synthetic")
            profile["model"]["framework"] = "isolated-test"
            profile["baseline"]["dp"] = 4
            profile["hardware"].update(devices=4, tp_group_size=4)
            info = checkpoint.inventory(root / role)
            profile["model"]["layer_types"] = switch_arch.inspect_config(root / role)["layer_types"]
            refs[side] = checkpoint.pin(info, profile["model"]["name"], "test")
        case = profiles["new"]
        lab.policy["runtime_sha256"] = digest("isolated timing contract")
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
        case["space"]["prefill_chunk"].append(512)
        case.update(
            checkpoints=refs,
            workloads=lab.case["workloads"],
            price=dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000),
        )
        arch = switch_arch.inspect_config(root / "new")
        catalog = dict(
            source_sha256=arch["sha256"],
            target_sha256=arch["sha256"],
            checkpoints_sha256=digest(refs),
            target_references=lab.policy["references"],
            reviewed=True,
            evidence="isolated shape test",
            cost_unit="hours",
            interactions=[],
            options={"reuse": dict(mode="reuse", cost=0, covers=arch["nodes"])},
        )
        rates = [
            dict(
                batch=b,
                prefill_tps=5000,
                decode_tps=1000,
                draft_tps=0,
                startup_ns=2000000,
                release_ns=1000000,
                group_ns=250000,
            )
            for b in (1, 5, 8, 16)
        ]
        cls.review = dict(
            schema=dispatch.SCHEMA,
            scope="offline_engine",
            case_sha256=digest(case),
            catalog_sha256=digest(catalog),
            workload_sha256=dispatch.pair.dataset.inspect()["workload_sha256"],
            hardware_sha256=arms["new_native"]["hardware_sha256"],
            old=profiles["old"],
            old_best=dict(
                runtime_sha256=arms["old_best"]["runtime_sha256"],
                evidence_sha256=digest("test evidence"),
                batches=rates,
            ),
            new_native=dict(runtime_sha256=lab.policy["runtime_sha256"], batches=rates),
            candidates=[
                dict(
                    runtime_sha256=arms["new_optimized"]["runtime_sha256"],
                    config=dict(case["baseline"], prefill_chunk=512),
                    batches=rates,
                )
            ],
        )
        cls.args = (root / "old", root / "new", case, catalog)
        cls.kw = dict(review=cls.review, review_sha256=digest(cls.review))
        cls.job = dispatch.prepare(*cls.args, **cls.kw)
        # Every mutation below leaves both local tokenizers untouched. Reuse the
        # actual checked encoding to avoid repeating the same 714 tokenizations.
        tokens = cls.job["reserves"]["entries"][0]["plan"]["preflight"]["tokens"]
        reuse = patch.object(dispatch.pair, "_encode", return_value=({"status": "encoded"}, tokens))
        reuse.start()
        cls.addClassCleanup(reuse.stop)
        case, book = cls.job["screen_case"], cls.job["reserves"]
        policy = dict(lab.policy, case_sha256=digest(case))
        _, cls.transition = dispatch._admit(
            dict(source=root / "old", target=root / "new"), case, catalog, None
        )
        cls.tuning = dict(profile_dir=fx.joint.EXAMPLES / "communication", policy=policy)
        cls.first = dispatch.ranking.rank(case, cls.transition, **cls.tuning, rewrite_reserves=book)
        cls.tuning["receipts"] = [lab.simulate(cls.first["next_request"])]
        cls.rank = dispatch.ranking.rank(case, cls.transition, **cls.tuning, rewrite_reserves=book)

    def test_exact_schedule_preflight_and_prices_rebuilt_from_review(self):
        job = self.job
        self.assertNotIn(dispatch.budget.PIN, self.args[2])
        self.assertEqual(job["screen_case"][dispatch.budget.PIN], digest(job["reserves"]))
        entry = job["reserves"]["entries"][0]
        plan = entry["plan"]
        self.assertFalse(job["device_requested"] or job["deployment_permitted"])
        self.assertEqual(entry["price"]["plan_sha256"], digest(plan))
        self.assertEqual(plan["preflight"]["profiles"]["new"], self.args[2])
        self.assertTrue(plan["preflight"]["engine_inputs_checked"])
        self.assertEqual(
            plan["preflight"]["profiles"]["configs"]["old_best"], self.review["old"]["baseline"]
        )
        for arm, spec in plan["arms"].items():
            role = "source" if arm == "old_best" else "target"
            self.assertEqual(
                spec["model_sha256"], self.args[2]["checkpoints"][role]["weights_sha256"]
            )
            self.assertEqual(spec["devices"], 4)
            capacity = plan["preflight"]["capacity"][arm]
            self.assertTrue(capacity["feasible"])
            self.assertEqual(capacity["requests"], 357)
            self.assertEqual([x["batch"] for x in capacity["batches"]], [1, 5, 8, 16])
        self.assertEqual(digest(self.review), self.kw["review_sha256"])

    def test_reject_cpu_identity_missing_prices_and_infeasible_capacity(self):
        for fault in (
            "cpu",
            "old",
            "stale",
            "scope",
            "runtime",
            "price",
            "capacity",
            "hardware",
            "cpu_prior",
            "unbound",
            "preselected",
        ):
            review = deepcopy(self.review)
            if fault == "cpu":
                review["old_native"] = review.pop("old_best")
            elif fault == "old":
                review["old_best"].pop("evidence_sha256")
            elif fault == "scope":
                review["scope"] = "cpu_diagnostic"
            elif fault == "runtime":
                review["candidates"][0]["runtime_sha256"] = review["new_native"]["runtime_sha256"]
            elif fault == "price":
                review["new_native"]["batches"].pop()
            elif fault == "capacity":
                review["old"]["baseline"]["max_model_len"] = 128
            elif fault == "hardware":
                review["old"]["hardware"]["devices"] = 5
            elif fault == "cpu_prior":
                review["old"]["scope"] = "cpu_diagnostic"
            elif fault == "unbound":
                review["new_native"]["runtime_sha256"] = digest(
                    ["unbound", self.args[2]["hardware"]]
                )
            elif fault == "preselected":
                review["passed"] = True
            pin = digest("stale") if fault == "stale" else digest(review)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                dispatch.prepare(*self.args, review=review, review_sha256=pin)

    def test_real_solver_preserves_joint_pin_and_blocks_synthetic_screen(self):
        case, tuning = self.job["screen_case"], self.tuning
        first, rank = self.first, self.rank
        self.assertTrue(first["decision"]["screen_budget"]["rewrite_reserved"])
        self.assertEqual(rank["action"], "screening_pass")
        self.assertEqual(rank["best_review_candidate"], rank["best_screened"])
        raw = {k: rank[k] for k in rank["joint_keys"]}
        self.assertEqual(digest(raw), rank["result_sha256"])
        with self.assertRaisesRegex(ValueError, "non-synthetic"):
            dispatch.replay(*self.args, **self.kw, tuning=tuning)
        with self.assertRaises(ValueError):
            dispatch.ranking.rank(case, self.transition, **tuning, rewrite_reserves={})
        with self.assertRaises(ValueError):
            dispatch.replay(*self.args, **self.kw, tuning=dict(tuning, decision=raw))

    def _boundary(self):
        # A private unit boundary, never returned to the live profile reader.
        # The public replay above must refuse the original synthetic trace.
        return dict(self.rank, synthetic_trace=False, profile_binding="capture")

    def test_selected_preserves_real_quote_and_reprices_the_handoff(self):
        rank = self._boundary()
        with patch.object(dispatch.budget, "_handoff", wraps=dispatch.budget._handoff) as gate:
            paid = dispatch._selected(self.job, rank)
        gate.assert_called_once()
        quote = rank["decision"]["rewrite_validation"]
        self.assertEqual(paid["limit_ns"], quote["available_ns"])
        self.assertEqual(digest(paid["plan"]), quote["plan_sha256"])
        self.assertEqual(digest(paid["price"]), quote["price_sha256"])
        self.assertEqual(digest(paid["decision"]), rank["result_sha256"])
        bad = deepcopy(rank)
        bad["decision"]["rewrite_validation"]["available_ns"] += 1
        bad["result_sha256"] = digest({k: bad[k] for k in bad["joint_keys"]})
        with self.assertRaisesRegex(ValueError, "screen handoff"):
            dispatch._selected(self.job, bad)
        with self.assertRaises(ValueError):
            dispatch._selected(self.job, dict(rank, best_review_candidate=None))
        with self.assertRaises(ValueError):
            dispatch._selected(
                self.job, dict(rank, policy=dict(rank["policy"], runtime_sha256=digest("drift")))
            )
        with self.assertRaisesRegex(ValueError, "unbound diagnostic references"):
            dispatch._selected(
                self.job,
                dict(
                    rank,
                    policy=dict(
                        rank["policy"],
                        references=[digest(["unbound", w]) for w in self.args[2]["workloads"]],
                    ),
                ),
            )

    def test_checked_task_authorization_and_exact_delegation_no_real_factory(self):
        paid = dispatch._selected(self.job, self._boundary())
        plan, decision = paid["plan"], paid["decision"]
        marks = [
            dict(
                sample_sha256=sample,
                ranks_sha256=digest(ranks),
                start_ns=1 + i * 10**8,
                end_ns=(i + 1) * 10**8,
            )
            for i, (sample, ranks) in enumerate(decision["screen_proofs"][0])
        ]
        lease = dict(
            step=0,
            lease_sha256=digest("test lease"),
            release_sha256=digest("test release"),
            hardware_sha256=plan["arms"]["new_native"]["hardware_sha256"],
            clock_sha256=digest("example clock"),
            start_ns=1,
            end_ns=marks[-1]["end_ns"] + 1,
            devices=4,
            activations=marks,
        )
        screen = dict(
            schema="switch-screen-leases/v1",
            clock_sha256=lease["clock_sha256"],
            plan_sha256=digest(plan),
            decision_sha256=digest(decision),
            leases=[lease],
        )
        task = register(dict(paid, screen_ledger=screen), 10**15)
        inputs = dict(screen_ledger=screen, task_manifest=task, task_sha256=digest(task))
        factory, sink = Mock(side_effect=AssertionError), Mock(side_effect=AssertionError)
        opts = dict(self.kw, tuning=self.tuning, factory=factory, audit=sink)
        # Keep the actual budget/account and task reconciliation, stub only the
        # upstream provenance boundary and the outbound caller-owned adapter.
        with (
            patch.object(dispatch, "replay", return_value=paid),
            patch.object(dispatch.engine, "collect_next", return_value="test-only") as send,
        ):
            for answer in (None, True, digest("old grant")):
                with self.assertRaisesRegex(ValueError, "exact engine authorization"):
                    dispatch.collect_next(*self.args, **opts, **inputs, authorize=lambda _: answer)
            denied = dict(task, limit_ns=1)
            auth = Mock(side_effect=digest)
            with self.assertRaises(ValueError):
                dispatch.collect_next(
                    *self.args,
                    **opts,
                    **dict(inputs, task_manifest=denied, task_sha256=digest(denied)),
                    authorize=auth,
                )
            auth.assert_not_called()
            send.assert_not_called()
            result = dispatch.collect_next(
                *self.args, **opts, **inputs, authorize=auth, timeout_s=9
            )
            self.assertEqual(result, "test-only")
            req = auth.call_args.args[0]
            self.assertEqual(req["section"], ["front", "batches"])
            self.assertEqual(req["old_best_sha256"], self.review["old_best"]["evidence_sha256"])
            send.assert_called_once_with(factory=factory, audit=sink, **paid, **inputs, timeout_s=9)
            factory.assert_not_called()
            sink.assert_not_called()

    def test_no_direct_plan_override_or_unbound_task(self):
        factory = Mock(side_effect=AssertionError)
        opts = dict(self.kw, tuning={}, factory=factory, audit=Mock(), authorize=Mock())
        for extra in ({}, dict(plan={}), dict(task_manifest={}, task_sha256=digest("not task"))):
            with self.assertRaises(ValueError):
                dispatch.collect_next(*self.args, **opts, **extra)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
