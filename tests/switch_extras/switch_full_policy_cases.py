"""End-to-end CPU policy checks with synthetic service clocks and real GP scoring."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import sys
import unittest
from unittest.mock import patch

import switch_joint_cases as fx
import switch_full_lookahead_cases as priced

rank, joint, digest = fx.rank, fx.joint, fx.digest


class FullPolicy(unittest.TestCase):
    def setUp(self):
        paths = patch.object(sys, "path", [str(fx.ROOT / "scripts"), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        f = self.f = fx.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["evidence"] = {}
        f.case["space"] = {name: [value] for name, value in f.case["baseline"].items()}
        f.case["space"]["prefill_chunk"] = [*range(128, 1024, 64), 1024, 4096]
        f.case["price"] = dict(card_seconds=2000, prefill_tps=1000, decode_tps=250, setup_s=1)
        self.configure()
        f.policy.update(budget=4, objective=rank.EFFICIENCY)
        joint.save(f.root / "case.json", f.case)

    def configure(self):
        self.f.space = fx.switch_space.enumerate_space(self.f.case)
        self.f.policy.update(case_sha256=digest(self.f.case))

    def prefix(self):
        f = self.f
        receipts = []
        for scale in (1.15, 1.02):
            req = f.plan(receipts)["decision"]["request"]
            self.assertNotIn("lookahead_graph_sha256", req)
            receipts.append(f.simulate(req, (scale, scale)))
        return receipts

    def cli(self, *args):
        f = self.f
        with redirect_stdout(StringIO()):
            joint.main(
                list(
                    map(
                        str, ["plan", f.root / "case.json", joint.EXAMPLES / "communication", *args]
                    )
                )
            )

    def test_flag_is_frozen_and_audit_compares_the_same_paid_history(self):
        f = self.f
        legacy = f.plan()["decision"]["request"]
        source = f.root / "input.json"
        joint.save(source, f.policy)
        f.policy["full_lookahead"] = True
        self.assertNotEqual(digest(f.policy), legacy["policy_sha256"])
        with self.assertRaises(ValueError):
            f.plan([f.simulate(legacy)])
        args = ["--decision-audit", "--calibration-audit"]
        for i, rec in enumerate(self.prefix()):
            path = f.root / f"stream-{i}.json"
            joint.save(path, rec)
            args.extend(["--receipt", path])
        out = f.root / "run"
        self.cli("--full-lookahead", "--policy", source, *args, "--out", out)
        result = joint.load(out / "decision.json")
        detail = joint.load(out / "decision-audit.json")
        report = joint.load(out / "report.json")
        self.assertEqual(joint.load(out / "policy.json"), f.policy)
        graph = report["lookahead_graph"]
        self.assertEqual(graph, detail["lookahead_graph"])
        self.assertEqual(
            (graph["candidates"], graph["directed_edges"], graph["with_successor"]), (13, 156, 13)
        )
        self.assertEqual(report["next_request"]["lookahead_graph_sha256"], graph["graph_sha256"])
        compare = detail["shortlist_comparison"]
        self.assertEqual(compare["full_choice"], report["next_request"]["candidate"])
        self.assertGreater(compare["score_delta"], 0)
        self.assertEqual(compare["full_score"], result["decision"]["ranking"][0][rank.EFFICIENCY])
        self.assertFalse(detail["service_evidence"] or report["device_requested"])
        self.cli("--policy", out / "policy.json", *args, "--replay", out)
        with self.assertRaises(ValueError):
            self.cli("--policy", source, *args, "--replay", out)

    def test_adaptive_flip_matches_full_posterior_and_never_uses_a_held_layout(self):
        import switch_adaptive_gp as solver

        unit = priced.FullLookahead()
        unit.setUp()
        outside = unit.small_pool("6dd2ec7b", (1.15, 1.02))
        f = unit.f
        f.policy.update(adaptive_gp=True)
        previous = f.select()["ranking"][0]
        self.assertTrue(previous["candidate"].startswith("e37d5d9f"))
        f.policy.update(full_lookahead=True)
        full = f.select()
        best = full["ranking"][0]
        self.assertEqual(best["candidate"], outside)
        self.assertGreater(best[rank.EFFICIENCY], previous[rank.EFFICIENCY] * 1.08)
        keys = sorted(set(f.items) - unit.seen)

        def encode(key):
            return rank.encode(f.case, f.items[key]["settings"], f.profile)

        oracle = solver.search(
            [encode(r["candidate"]) for r in f.rows],
            [r["margins"] for r in f.rows],
            [encode(k) for k in keys],
            card_seconds=[f.items[k]["card_seconds"] for k in keys],
            successors=[[i != j for j in keys] for i in keys],
        )
        self.assertEqual(keys[oracle[0]["index"]], outside)
        self.assertAlmostEqual(best[rank.EFFICIENCY], oracle[0][rank.EFFICIENCY], places=14)
        held = rank.select(
            f.case,
            f.items,
            f.profile,
            f.policy,
            f.rows,
            rewrite_recall={"held": {outside: ["review"]}},
        )
        self.assertNotIn(outside, {r["candidate"] for r in held["ranking"]})
        self.assertEqual(held["lookahead_graph"]["directed_edges"], 12 * 11)
        self.assertNotEqual(
            held["lookahead_graph"]["graph_sha256"], full["lookahead_graph"]["graph_sha256"]
        )

    def test_adaptive_final_draw_pins_full_rate_before_verified_failure(self):
        f = self.f
        f.policy.update(adaptive_gp=True, full_lookahead=True)
        prefix = self.prefix()
        step = f.plan(prefix)["decision"]
        fee = step["ranking"][0][rank.EFFICIENCY]
        rec = f.simulate(step["request"], (1.05, 1.07))
        rec.update(continuation_floor=99, lookahead_graph={"candidates": 0})
        last = f.plan([*prefix, rec])["decision"]
        self.assertEqual(last["method"], "one")
        self.assertEqual(last["lookahead_graph"]["directed_edges"], 0)
        self.assertEqual(last["continuation_floor"], fee)
        self.assertEqual(last["conditional_on_step"], 2)
        self.assertEqual(
            last["action"],
            "screen"
            if max(r["continuation_value"] for r in last["ranking"]) > 0
            else "efficiency_stop",
        )
        changed = deepcopy(step["request"])
        changed["lookahead_graph_sha256"] = digest("different admissible costs")
        with self.assertRaises(ValueError):
            f.plan([*prefix, f.simulate(changed)])

    def test_same_choice_can_move_the_last_attempt_across_the_stop_threshold(self):
        f = self.f
        f.policy["adaptive_gp"] = True
        forecasts = []
        for full in (False, True):
            # Reissue the entire synthetic prefix under each policy. The
            # settings and clocks match but the request hashes must differ.
            f.policy["full_lookahead"] = full
            receipts = self.prefix()
            step = f.plan(receipts)["decision"]
            req = step["request"]
            self.assertEqual(req["treatment"]["prefill_chunk"], 4096)
            miss = f.simulate(req)
            gain = 0.094921875
            for cell in miss["cells"]:
                for pair in cell["pairs"]:
                    for arm in pair:
                        if arm["arm"] != "control":
                            for row in arm["requests"]:
                                row.update(
                                    first_ms=2.01,
                                    last_ms=2.01 + 2 * (1 - gain),
                                    end_ms=6 / (1 + gain),
                                )
            result = f.plan([*receipts, miss])
            last = result["decision"]
            self.assertEqual(last["conditional_on_step"], 2)
            self.assertEqual(last["action"], "efficiency_stop" if full else "screen")
            self.assertEqual("request" in last, not full)
            best = last["ranking"][0]
            self.assertEqual(best["continuation_value"] > 0, not full)
            forecasts.append((digest(req), last["continuation_floor"], best[rank.EFFICIENCY]))
        self.assertNotEqual(forecasts[0][0], forecasts[1][0])
        self.assertAlmostEqual(forecasts[0][2], forecasts[1][2], places=13)
        self.assertLess(forecasts[0][1], forecasts[0][2])
        self.assertLess(forecasts[1][2], forecasts[1][1])

    def test_probability_without_prices_and_independent_marginal_fallback(self):
        f = self.f
        f.case.pop("price")
        f.policy.pop("objective")
        f.policy.update(full_lookahead=True)
        self.configure()
        history = self.prefix()
        step = f.plan(history)["decision"]
        self.assertEqual(step["lookahead_graph"]["directed_edges"], 156)
        self.assertEqual(step["method"], "two")
        self.assertNotIn("expected_card_seconds", step["ranking"][0])
        last = f.plan([*history, f.simulate(step["request"], (1.05, 1.07))])["decision"]
        self.assertEqual(last["method"], "one")
        self.assertEqual(last["lookahead_graph"]["directed_edges"], 0)

    def test_dense_space_keeps_every_edge_after_two_paid_trials(self):
        f = self.f
        f.case["space"]["prefill_chunk"] = list(range(128, 4097, 128))
        f.case["space"]["max_num_batched_tokens"] = [4096, 6144, 8192, 12288, 16384]
        f.case.update(max_trials=4096, max_candidates=128)
        self.configure()
        f.policy.update(full_lookahead=True)
        self.assertEqual(len(f.space["candidates"]), 128)
        prefix = self.prefix()
        with patch.object(rank, "search", wraps=rank.search) as forecast:
            step = f.plan(prefix)["decision"]
        forecast.assert_called_once()
        edges = forecast.call_args.kwargs["successors"]
        self.assertEqual(len(edges), 126)
        self.assertTrue(all(sum(row) == 125 and not row[i] for i, row in enumerate(edges)))
        self.assertEqual(step["lookahead_graph"]["directed_edges"], 15750)
        self.assertEqual(len(step["ranking"]), 12)

    def test_strict_policy_and_reprofile_keep_explicit_opt_in(self):
        f = self.f
        for invalid in (1, 0, None, "true", []):
            policy = dict(f.policy, full_lookahead=invalid)
            with self.assertRaisesRegex(ValueError, "full_lookahead"):
                fx.evidence.validate_policy(f.case, f.profile, policy)
            with self.assertRaisesRegex(ValueError, "full_lookahead"):
                rank.select(f.case, {}, f.profile, policy, [])
        src = f.root / "disabled.json"
        joint.save(src, dict(f.policy, full_lookahead=False))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.cli("--policy", src, "--full-lookahead", "--out", f.root / "invalid")
        f.policy.pop("objective")
        f.policy["full_lookahead"] = True
        first = f.plan()["decision"]["request"]
        complete = f.plan([f.simulate(first)])
        after = fx.switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        future = joint.preview(f.case, f.policy, complete, after, f.root, root=f.root)
        self.assertTrue(joint.load(f.root / "next-policy.json")["full_lookahead"])
        self.assertTrue(future["decision"]["full_lookahead"])
        self.assertEqual(future["observations"], [])

    def test_paid_interruption_reprices_entire_graph_before_retry(self):
        from switch_screen_risk_cases import PaidChoices

        class Replay(PaidChoices):
            pass

        self.addCleanup(Replay.doClassCleanups)
        Replay.setUpClass()
        trial = Replay()
        trial.f.policy.update(full_lookahead=True, adaptive_gp=True)
        for risk, candidates, edges, chunk, deficit in (
            (False, 2, 1, 2048, 10**10 - 4),
            (True, 1, 0, 4096, 0),
        ):
            with self.subTest(risk=risk):
                retry, result, _, inputs = trial.pair(risk)
                graph = retry["lookahead_graph"]
                self.assertEqual(
                    (graph["candidates"], graph["directed_edges"]), (candidates, edges)
                )
                request = retry["request"]
                self.assertEqual(request["lookahead_graph_sha256"], graph["graph_sha256"])
                self.assertEqual(request["treatment"]["prefill_chunk"], chunk)
                self.assertEqual(result["decision"]["rewrite_validation"]["deficit_ns"], deficit)
                self.assertEqual(
                    result["decision"]["action"], "screening_pass" if risk else "budget_review"
                )
                audit = {}
                self.assertEqual(trial.replay(*inputs, _decision_audit=audit), result)
                self.assertEqual(audit["status"], "not_scored")
