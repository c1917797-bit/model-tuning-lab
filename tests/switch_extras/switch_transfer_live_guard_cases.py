"""Disposable service ledgers for live safety checks and dated holdouts."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_transfer_state_cases as states
from switch_holdout_cases import digest, transfer


class LiveGuards(unittest.TestCase):
    def setUp(self):
        self.fx = states.CheckpointEvidence()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)

    def test_renewing_review_cannot_hide_unchanged_target_failure(self):
        failed = self.fx.add(1, "Target", "new", bad=True)
        target = self.fx.add(4, "Target", "new")
        for enabled in (False, None, True):
            with self.subTest(enabled=enabled):
                if enabled is None:
                    self.fx.f.policy.pop("allow_transfer")
                else:
                    self.fx.f.policy["allow_transfer"] = enabled
                item, decision = self.fx.plan(target)
                self.assertEqual(item["memory"]["route"], "avoid")
                self.assertEqual(decision["action"], "no_candidate")
                self.assertEqual([x["id"] for x in item["memory"]["evidence"]], [failed])
                self.assertIsNone(item["transfer"])
                for change in (
                    dict(implementation="updated"),
                    dict(weights_sha256=digest("different state")),
                    dict(before="2026-11-01"),
                ):
                    _, allowed = self.fx.plan(target, **change)
                    self.assertEqual(allowed["action"], "screen")

    def test_disabled_transfer_neither_fits_nor_imports_unrelated_vetoes(self):
        self.fx.add(1, "Other", "other")
        target = self.fx.add(4, "Target", "new")
        self.assertIsNotNone(self.fx.plan(target)[0]["transfer"])
        self.fx.add(2, "Third", "third", bad=True)
        with (
            patch.object(transfer, "_features", side_effect=AssertionError("borrowed context")),
            patch.object(transfer, "_fit", side_effect=AssertionError("fit without opt-in")),
        ):
            for day in ("2026-11-02", "2026-11-04"):
                item, decision = self.fx.plan(target, before=day, allow_transfer=False)
                self.assertIsNone(item["transfer"])
                self.assertEqual(item["memory"]["evidence"], [])
                self.assertEqual(decision["action"], "screen")

    def test_only_historical_replay_can_use_a_since_expired_runtime_review(self):
        guard = self.fx.guard
        approvals = guard.pair()
        # Both runtime approvals were recorded on 11/03. The target ran on
        # 11/04, and the fixture's current date is 12/30.
        key = digest(self.fx.f.cfg)
        original = guard.live(guard.target, reviews=approvals, **guard.identity)
        score = original[key]["posterior"]
        for runtime in ("new", "r"):
            with self.subTest(runtime=runtime):
                bundle = deepcopy(approvals)
                review = bundle[digest(runtime)]["review"]
                review["review_by"] = "2026-11-04"
                trial = guard.data.report(runtime_reviews=bundle)["trials"][-1]
                self.assertEqual(trial["predictions"]["calibrated"], score)
                self.assertEqual(guard.live(guard.target, reviews=bundle, **guard.identity), {})
                review["review_by"] = "2026-11-03"
                trial = guard.data.report(runtime_reviews=bundle)["trials"][-1]
                self.assertEqual(trial["abstention"], "runtime_review_required")
                review["review_by"] = "2026-12-30"
                fresh = guard.live(guard.target, reviews=bundle, **guard.identity)
                self.assertEqual(fresh[key]["posterior"], score)
