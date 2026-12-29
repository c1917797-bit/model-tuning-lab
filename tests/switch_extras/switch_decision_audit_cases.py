"""Shadow decisions on verified synthetic screens and the pinned rewrite workload."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import sys
import unittest
from unittest.mock import patch

import switch_adaptive_replay_cases as fx
import switch_rewrite_budget_cases as paid

joint = fx.fx.joint
rank = fx.rank
digest = fx.fx.digest

with patch.object(sys, "path", [str(fx.fx.ROOT / "scripts"), *sys.path]):
    import switch_decision_audit as audit


class DecisionAudit(unittest.TestCase):
    def setUp(self):
        paths = patch.object(sys, "path", [str(fx.fx.ROOT / "scripts"), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        trial = self.trial = fx.AdaptiveReplay()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        self.f = trial.f

    def replay(self, receipts, output, **kwargs):
        f = self.f
        return rank.plan(
            f.case,
            f.space,
            f.profile,
            f.policy,
            receipts,
            root=f.root,
            _decision_audit=output,
            **kwargs,
        )

    def test_only_a_verified_final_prefix_is_audited(self):
        receipts, prior = self.trial.prefix()
        for history, expected in (([], self.f.plan([])), (receipts, prior)):
            out = {}
            with patch.object(audit, "audit", wraps=audit.audit) as seen:
                self.assertEqual(self.replay(history, out), expected)
            seen.assert_called_once()
            self.assertEqual(out["decision_sha256"], digest(expected["decision"]))
            self.assertEqual(out["observations_sha256"], digest(expected["observations"]))
            self.assertFalse(
                out["device_requested"] or out["deployment_permitted"] or out["service_evidence"]
            )
            self.assertNotIn("request", out)
            if history:
                self.assertEqual([r["design"]["seed"] for r in out["runs"]], [7, 31, 53])
                self.assertTrue(out["runs"][-1]["design"]["refinement"])
                self.assertEqual(
                    out["runs"][0]["choice"], prior["decision"]["request"]["candidate"]
                )
            else:
                self.assertEqual(out["status"], "not_scored")
                self.assertNotIn("runs", out)
        bad = deepcopy(receipts)
        bad[-1]["request_sha256"] = digest("drift")
        empty = {}
        with self.assertRaises(ValueError):
            self.replay(bad, empty)
        self.assertEqual(empty, {})

    def test_legacy_unpriced_ranking_is_not_repriced(self):
        f = self.f
        f.case.pop("price")
        f.policy.pop("adaptive_gp")
        f.policy.pop("objective")
        f.policy.update(case_sha256=digest(f.case))
        receipts, expected = self.trial.prefix()
        out = {}
        self.assertEqual(self.replay(receipts, out), expected)
        self.assertEqual((out["metric"], out["solver"]), ("two", "legacy"))
        self.assertNotIn("fee_limits", out)
        self.assertNotIn("refinement", out["runs"][-1]["design"])

    def test_quote_bound_exact_tie_capacity_and_free_failure(self):
        ns = 10**9
        for quoted in (2 * ns - 1, 2 * ns):
            limit = audit.boundary(0.5, 0.25, ns, 4 * ns, quoted)
            self.assertEqual(limit["profitable_through_ns"], 2 * ns - 1)
            self.assertEqual(limit["headroom_ns"], 2 * ns - 1 - quoted)
            self.assertEqual(limit["profitable_at_quote"], quoted < 2 * ns)
            self.assertEqual(limit["first_rejection"], "efficiency")
        limit = audit.boundary(0.5, 0.25, ns, 2 * ns, ns)
        self.assertEqual(limit["profitable_through_ns"], ns)
        self.assertEqual(limit["first_rejection"], "budget")
        self.assertIsNone(audit.boundary(0.25, 0.25, ns, 2 * ns, 0)["profitable_through_ns"])
        with self.assertRaises(ValueError):
            audit.boundary(0.5, 0.25, ns, 2 * ns, ns + 1)

    def test_cli_audits_stop_and_continue_without_changing_primary_files(self):
        rec, prior = self.trial.prefix()
        root = self.f.root
        joint.save(root / "policy.json", self.f.policy)
        joint.save(root / "case.json", self.f.case)
        for k, clocks in enumerate((fx.STOP, fx.CONTINUE)):
            args = [
                "plan",
                root / "case.json",
                joint.EXAMPLES / "communication",
                "--policy",
                root / "policy.json",
                "--adaptive-gp",
                "--calibration-audit",
            ]
            for i, item in enumerate([*rec, self.trial.miss(prior, clocks)]):
                path = root / f"r{k}-{i}.json"
                joint.save(path, item)
                args.extend(["--receipt", path])
            out = root / f"out{k}"
            plain = root / f"plain{k}"
            with redirect_stdout(StringIO()):
                joint.main(list(map(str, [*args, "--out", plain])))
                for mode in ("--out", "--replay"):
                    joint.main(list(map(str, [*args, "--decision-audit", mode, out])))
                with self.assertRaisesRegex(ValueError, "drift"):
                    joint.main(list(map(str, [*args, "--replay", out])))
            self.assertFalse((plain / "decision-audit.json").exists())
            self.assertEqual(
                (out / "decision.json").read_bytes(), (plain / "decision.json").read_bytes()
            )
            snap = joint.load(out / "decision-audit.json")
            report = joint.load(out / "report.json")
            self.assertEqual(report["decision_audit_sha256"], digest(snap))
            self.assertEqual(report["decision_stability"], snap["status"])
            self.assertEqual(report["action"], ("efficiency_stop", "screen")[k])
            self.assertEqual(bool(k), bool(report["next_request"]))
            self.assertEqual(snap["metric"], "continuation_value")
            self.assertFalse(snap["rewrite_reserved"])
            limit = next(iter(snap["fee_limits"].values()))
            self.assertEqual(limit["terminal_ns"], 0)
            self.assertEqual(limit["profitable_at_quote"], bool(k))

    def test_four_width_reserve_remains_frozen_in_fee_audit(self):
        f = self.f
        chunks = (128, 256, 384, 512)
        entries = paid.checked_entries(f.root, chunks)
        book = paid.budget.book(entries)
        case = deepcopy(entries[0]["plan"]["preflight"]["profiles"]["new"])
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
        case["space"]["prefill_chunk"] = [*chunks, case["baseline"]["prefill_chunk"]]
        case["workloads"] = f.case["workloads"]
        case["price"] = dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000)
        case[paid.budget.PIN] = digest(book)
        f.case = case
        f.space = paid.switch_space.enumerate_space(case)
        f.policy.update(case_sha256=digest(case), budget=4)
        history = []
        for _ in range(3):
            step = self.replay(history, None, rewrite_reserves=book)["decision"]
            history.append(f.simulate(step["request"], (1.05, 1.07)))
        audit_out = {}
        normal = self.replay(history, None, rewrite_reserves=book)
        result = self.replay(history, audit_out, rewrite_reserves=book)
        self.assertEqual(normal, result)
        self.assertTrue(audit_out["rewrite_reserved"])
        for row in result["decision"]["ranking"]:
            cut = audit_out["fee_limits"][row["candidate"]]
            self.assertEqual(row["rewrite_reserve"]["total_ns"], cut["terminal_ns"])
            self.assertGreater(cut["terminal_ns"], 0)
            self.assertEqual(cut["profitable_at_quote"], row["continuation_value"] > 0)
        for entry in entries:
            quote = paid.budget.cost.estimate(**entry)
            key, _ = paid.budget._quote(**entry, report=quote)
            self.assertEqual(book["quotes"][key]["total_ns"], quote["total_ns"])
            self.assertEqual(quote["counts"]["scheduled_requests"], 23120)
            self.assertEqual(quote["counts"]["padding"], 272)
