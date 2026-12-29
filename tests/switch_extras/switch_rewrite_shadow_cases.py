"""Local fixed-batch ablation at a verified prefix, using only synthetic screens."""

import json
import sys
import unittest
from unittest.mock import Mock, patch

import switch_joint_cases as fixtures

digest = fixtures.digest
rank = fixtures.rank
NS = 10**9


def shadow(recall, *, calibration=False):
    with patch.object(sys, "path", [str(fixtures.ROOT / "scripts"), *sys.path]):
        from switch_rewrite_shadow import Shadow

    return Shadow(recall, "2025-01-03", calibration=calibration)


class FixedPrefixComparison(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.Decisions()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.case["baseline"]["prefill_chunk"] = 4096
        self.rows = []
        self.seen = set()

    def pool(self, charges, *, held, limit=50):
        """Only screen and terminal prices are injected into the real selector."""
        self.items = {}
        self.keys = {}
        for chunk, (screen, terminal) in charges.items():
            settings = dict(self.f.case["baseline"], prefill_chunk=chunk)
            key = self.keys[chunk] = digest(settings)
            self.items[key] = dict(
                candidate=key,
                settings=settings,
                memory=dict(route="unknown", evidence=[]),
                transfer=None,
                heuristic=-chunk,
                primary_mechanisms=1,
                card_seconds=screen,
                rewrite_reserve=dict(total_ns=terminal * NS),
            )
        self.recall = {"held": {self.keys[held]: ["old_best.batch16.regression.requests_per_s"]}}
        self.f.case.update(
            price=dict(card_seconds=limit, setup_s=0),
            rewrite_reserves_sha256=digest(["fixture", self.recall, self.items]),
        )
        self.f.policy["case_sha256"] = digest(self.f.case)

    def choose(self, reviewed, audit=None):
        return rank.select(
            self.f.case,
            self.items,
            self.f.profile,
            self.f.policy,
            self.rows,
            continuation_floor=audit.floor if audit else None,
            gp_history=audit.history if audit else None,
            rewrite_recall=self.recall if reviewed else None,
        )

    def miss(self, choice):
        request = choice["request"]
        receipt = self.f.simulate(request, (1.15, 1.3))
        row = fixtures.evidence.verify(self.f.case, self.f.policy, request, receipt, self.seen)
        self.assertFalse(row["screening_pass"])
        row["screen_usage"] = rank.switch_screen_usage.assess(
            self.f.case, request, receipt, self.items[row["candidate"]]["card_seconds"]
        )
        self.rows.append(row)
        return receipt

    def compare(self, audit, change):
        actual = self.choose(True)
        baseline = self.choose(False, audit)
        self.assertEqual(actual["screen_budget"], baseline["screen_budget"])
        unchanged = digest([actual, baseline, self.rows])
        draw = Mock(return_value=baseline)
        audit.capture(actual, draw)
        draw.assert_called_once_with()
        self.assertEqual(digest([actual, baseline, self.rows]), unchanged)
        summary = audit.summary()
        self.assertNotIn('"request":', json.dumps(summary, sort_keys=True))
        pair = summary["draws"][-1]
        self.assertEqual(pair["change"], change)
        self.assertEqual(pair["budget_sha256"], digest(actual["screen_budget"]))
        self.assertIsNone(summary["actual_savings_ns"])
        self.assertFalse(summary["service_evidence"] or summary["deployment_permitted"])
        for name, result in (("reviewed", actual), ("baseline", baseline)):
            self.assertEqual(pair[name]["action"], result["action"])
            self.assertEqual(pair[name]["candidate"], result.get("request", {}).get("candidate"))
            if "ranking" in result:
                self.assertEqual(pair[name]["method"], result["method"])
                self.assertEqual(pair[name]["ranking_sha256"], digest(result["ranking"]))
        return actual, baseline

    def test_same_winner_does_not_make_the_receipt_interchangeable(self):
        self.pool({128: (3, 5), 256: (3, 5)}, held=256)
        reviewed, baseline = self.choose(True), self.choose(False)
        self.assertEqual(reviewed["screen_budget"], baseline["screen_budget"])
        request = reviewed["request"]
        self.assertEqual(request["candidate"], self.keys[128])
        self.assertEqual(
            {k: v for k, v in request.items() if k != "rewrite_history_sha256"},
            baseline["request"],
        )
        receipt = self.miss(reviewed)
        with self.assertRaisesRegex(ValueError, "contract drift"):
            fixtures.evidence.verify(
                self.f.case, self.f.policy, baseline["request"], receipt, set()
            )

    def test_same_candidate_can_change_the_two_step_policy_before_divergence(self):
        self.pool({n: (3, 5) for n in (128, 256, 512, 1024)}, held=1024)
        self.f.policy["objective"] = rank.EFFICIENCY
        audit = shadow(self.recall)
        for chunk in (128, 256):
            reviewed, _ = self.compare(audit, "same")
            self.assertEqual(reviewed["request"]["candidate"], self.keys[chunk])
            self.miss(reviewed)
            audit.advance(self.rows[-1])
        reviewed, baseline = self.compare(audit, "method_only")
        self.assertEqual(reviewed["screen_budget"]["remaining_ns"], 44 * NS)
        self.assertEqual(reviewed["request"]["candidate"], self.keys[512])
        self.assertEqual(baseline["request"]["candidate"], self.keys[512])
        self.assertEqual((reviewed["method"], baseline["method"]), ("one", "two"))
        self.assertGreater(baseline["ranking"][0][rank.EFFICIENCY], 0)
        pair = audit.summary()["draws"][-1]
        self.assertNotEqual(pair["reviewed"]["ranking_sha256"], pair["baseline"]["ranking_sha256"])
        self.assertFalse(audit.summary()["diverged"])
        self.miss(reviewed)
        audit.advance(self.rows[-1])
        self.assertEqual(audit.floor, baseline["ranking"][0][rank.EFFICIENCY])
        # With the reviewed branch's absent floor, the shadow would falsely
        # claim another trial. Its own previous policy actually says to stop.
        self.assertEqual(self.choose(False)["request"]["candidate"], self.keys[1024])
        stopped, next_step = self.compare(audit, "indirect")
        self.assertEqual(stopped["action"], "no_candidate")
        self.assertEqual(next_step["action"], "efficiency_stop")
        self.assertEqual(next_step["continuation_floor"], audit.floor)
        self.assertTrue(audit.summary()["diverged"])
        self.assertEqual(len(audit.summary()["draws"]), 4)

    def test_first_divergence_stops_drawing_even_with_a_new_paid_result(self):
        self.pool({128: (3, 5), 256: (3, 5), 512: (3, 5)}, held=128)
        audit = shadow(self.recall)
        reviewed, baseline = self.compare(audit, "direct_hold")
        self.assertEqual(reviewed["request"]["candidate"], self.keys[256])
        self.assertEqual(baseline["request"]["candidate"], self.keys[128])
        self.assertTrue(audit.summary()["diverged"])
        frozen = digest(audit.summary()["draws"])
        self.miss(reviewed)
        audit.advance(self.rows[-1])
        draw = Mock(side_effect=AssertionError("no counterfactual observation after divergence"))
        audit.capture(self.choose(True), draw)
        draw.assert_not_called()
        self.assertEqual(digest(audit.summary()["draws"]), frozen)

    def test_affordable_successor_removal_changes_an_unheld_first_choice(self):
        # A -> C fits exactly. Without C, A -> B costs 12 but B -> A costs 10.
        self.pool({128: (6, 2), 256: (2, 4), 512: (1, 3)}, held=512, limit=10)
        audit = shadow(self.recall)
        reviewed, baseline = self.compare(audit, "indirect")
        self.assertEqual(reviewed["seed_constraint"], "preserve_affordable_successor")
        self.assertEqual(reviewed["request"]["candidate"], self.keys[256])
        self.assertEqual(baseline["request"]["candidate"], self.keys[128])
        self.assertTrue(audit.summary()["diverged"])

    def test_one_ns_difference_is_not_a_paired_decision(self):
        self.pool({128: (3, 5), 256: (3, 5)}, held=256)
        audit = shadow(self.recall)
        other = self.choose(False)
        other["screen_budget"]["remaining_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "different shadow budgets"):
            audit.capture(self.choose(True), lambda: other)
        self.assertEqual(audit.summary()["draws"], [])

    def test_redraw_without_an_observation_does_not_train_the_shadow(self):
        self.pool({128: (3, 5), 256: (3, 5)}, held=256)
        audit = shadow(self.recall, calibration=True)
        self.compare(audit, "same")
        reviewed, _ = self.compare(audit, "same")
        self.assertEqual(audit.history, [])
        self.assertIsNone(audit.floor)
        self.miss(reviewed)
        row = self.rows[-1]
        with self.assertRaisesRegex(ValueError, "different observed treatment"):
            audit.advance(dict(row, candidate=self.keys[256]))
        self.assertEqual(audit.history, [])
        audit.advance(row)
        self.assertEqual(len(audit.history), 1)
        self.assertEqual(audit.history[0]["evidence"], row["evidence"])
        with self.assertRaises(ValueError):
            audit.advance(row)
        self.assertEqual(len(audit.history), 1)
        self.compare(audit, "direct_hold")
        self.assertTrue(audit.summary()["diverged"])
