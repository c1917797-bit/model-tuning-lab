"""Replay eligibility against actual ranking in isolated, temporary review ledgers."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_transfer_guard_cases as guards
from switch_holdout_cases import digest

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_joint_rank as ranking


class TransferIdentity(unittest.TestCase):
    def setUp(self):
        self.guard = guards.TransferGuards()
        self.guard.setUp()
        self.addCleanup(self.guard.doCleanups)
        self.data = self.guard.data
        self.f = self.guard.f

    def prepared(self, case):
        f = self.f
        policy = dict(
            f.policy,
            case_sha256=digest(case),
            cost=0,
            references=[digest([case["model"]["name"], w]) for w in case["workloads"]],
        )
        profile = dict(
            f.profile, features=dict(compute=0.1, communication=0.8, memory=0.05, gap=0.05)
        )
        space = dict(
            candidates=[f.cfg],
            estimates=[dict(devices=4, headroom_gib=10)],
            baseline_estimate=dict(devices=4),
        )
        return ranking.prepare(case, space, profile, policy, root=f.root, before="2026-11-04")[
            digest(f.cfg)
        ]

    def test_exact_target_retest_is_not_a_second_cross_model_attempt(self):
        source = self.data.add(1, "A")
        previous = self.data.add(2, "Target")
        again = self.data.add(4, "Target")
        case = self.data.cases[again]
        item = self.prepared(case)
        self.assertEqual([x["id"] for x in item["memory"]["evidence"]], [previous])
        self.assertIsNone(item["transfer"])
        report = self.data.report()
        self.assertEqual(report["targets"], 3)
        self.assertEqual(report["common"]["count"], 1)
        retest = report["trials"][-1]
        self.assertEqual(retest["exact_ids"], [previous])
        self.assertEqual(retest["nearest_id"], source)
        self.assertAlmostEqual(retest["raw_nearest"], 0.6)
        self.assertEqual(retest["abstention"], "exact_history")
        for strategy in ("nearest", "calibrated"):
            self.assertIsNone(retest["predictions"][strategy])
            self.assertFalse(retest["attempts"][strategy])
            self.assertEqual(report["strategies"][strategy]["attempts"], 1)
        self.assertEqual(self.guard.live(case), {})

    def test_exact_failure_remains_a_veto_for_both_transfer_strategies(self):
        source = self.data.add(1, "A")
        failed = self.data.add(2, "Target", bad=True)
        again = self.data.add(4, "Target")
        self.assertEqual(self.prepared(self.data.cases[again])["memory"]["route"], "avoid")
        report = self.data.report()
        trial = report["trials"][-1]
        self.assertEqual(trial["blocked_by"], [failed])
        self.assertEqual(trial["exact_ids"], [failed])
        self.assertEqual(trial["abstention"], "negative_veto")
        self.assertEqual(trial["nearest_id"], source)
        self.assertAlmostEqual(trial["raw_nearest"], 0.6)
        self.assertIsNone(report["trials"][1]["gain"])
        for strategy in ("nearest", "calibrated"):
            self.assertFalse(trial["attempts"][strategy])
            self.assertEqual(report["strategies"][strategy]["negative_transfers"], 1)

    def test_other_source_veto_does_not_depend_on_the_nearest_id(self):
        source = self.data.add(1, "A")
        failed = self.data.add(2, "B", bad=True)
        self.data.add(4, "Target")
        trial = self.data.report()["trials"][-1]
        self.assertEqual(trial["blocked_by"], [failed])
        self.assertEqual(trial["nearest_id"], source)
        self.assertAlmostEqual(trial["raw_nearest"], 0.6)
        self.assertFalse(trial["attempts"]["nearest"])
        self.assertFalse(trial["attempts"]["calibrated"])

    def test_same_day_review_is_not_an_exact_prior(self):
        self.data.add(1, "A")
        self.data.add(2, "Target", bad=True, review=4)
        again = self.data.add(4, "Target")
        case = self.data.cases[again]
        expected = self.prepared(case)["transfer"]["posterior"]
        trial = self.data.report()["trials"][-1]
        self.assertEqual(trial["predictions"]["calibrated"], expected)
        self.assertTrue(trial["attempts"]["nearest"])
        self.assertEqual(trial["exact_ids"], [])
        self.assertEqual(trial["blocked_by"], [])

    def test_runtime_review_must_still_cover_the_requested_day(self):
        # The fixture clock says 2026-12-30. Review validity includes its last day.
        bundle = self.guard.pair()
        # A fresh transition prevents an exact historical match masking the runtime check.
        subject = dict(self.guard.identity, transition_sha256=digest("next transition"))
        for runtime in ("new", "r"):
            row = bundle[digest(runtime)]["review"]
            row["review_by"] = "2026-12-30"
            for before, eligible in (
                ("2026-11-03", False),
                ("2026-11-04", True),
                (None, True),
                ("2026-12-30", True),
                ("2026-12-31", False),
            ):
                with self.subTest(runtime=runtime, before=before):
                    fit = self.guard.live(
                        self.guard.target, before=before, reviews=bundle, **subject
                    )
                    self.assertEqual(bool(fit), eligible)
            row["review_by"] = "2027-01-01"
