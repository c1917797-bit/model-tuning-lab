"""Historical review windows in a disposable joint ledger, never service results."""

import json
import unittest
from unittest.mock import patch

import switch_holdout_cases as fixture
from switch_holdout_cases import digest, memory, transfer


class TransferDates(unittest.TestCase):
    def setUp(self):
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.f = self.data.f

    def review(self, key, **changes):
        ledger = json.loads(self.f.ledger.read_text())
        for field, value in changes.items():
            if value is None:
                del ledger[key][field]
            else:
                ledger[key][field] = value
        self.f.ledger.write_text(json.dumps(ledger))

    def trials(self, before=None):
        return {r["id"]: r for r in self.data.report(before=before)["trials"]}

    def live(self, target, before=None):
        case = self.data.cases[target]
        policy = dict(
            self.f.policy,
            case_sha256=digest(case),
            references=[digest([case["model"]["name"], w]) for w in case["workloads"]],
        )
        return bool(
            transfer.priors(self.f.root, case, policy, self.f.profile, [self.f.cfg], before=before)
        )

    def test_outer_cutoff_includes_last_day_but_does_not_set_training_day(self):
        source = self.data.add(1, "A", review=2)
        target = self.data.add(5, "T", review=6)
        self.review(source, review_by="2026-11-05")
        self.review(target, review_by="2026-11-10")
        # Both reviews have expired by the fixture clock (2026-12-30).
        self.assertEqual(self.trials(), {})
        self.assertEqual(set(self.trials("2026-11-06")), {source})
        observed = self.trials("2026-11-11")
        self.assertEqual(set(observed), {target})
        self.assertEqual(observed[target]["train_ids"], [source])
        self.assertTrue(observed[target]["attempts"]["calibrated"])
        self.assertEqual(self.trials("2026-11-12"), {})

    def test_same_historical_cutoff_is_stable_across_today_expiry(self):
        bad = self.data.add(1, "Veto", bad=True)
        target = self.data.add(4, "T")
        self.review(bad, review_by="2026-11-15")
        for day in (12, 15, 16):
            with (
                self.subTest(today=day),
                patch.object(memory.date, "today", return_value=memory.date(2026, 11, day)),
            ):
                rows = self.trials("2026-11-10")
                self.assertIn(bad, set(rows))
                self.assertEqual(rows[target]["blocked_by"], [bad])
                self.assertEqual(rows[target]["abstention"], "negative_veto")

    def test_negative_valid_through_target_day_only(self):
        source = self.data.add(1, "A")
        bad = self.data.add(2, "Veto", bad=True)
        first = self.data.add(5, "First", review=8)
        second = self.data.add(6, "Second")
        self.review(bad, review_by="2026-11-05")
        rows = self.trials()
        self.assertNotIn(bad, set(rows))
        self.assertEqual(rows[first]["blocked_by"], [bad])
        self.assertIsNone(rows[first]["predictions"]["calibrated"])
        self.assertEqual(rows[second]["blocked_by"], [])
        self.assertEqual(rows[second]["train_ids"], [source])
        self.assertTrue(rows[second]["attempts"]["calibrated"])

    def test_same_day_late_and_undated_reviews_do_not_train_earlier_targets(self):
        good = self.data.add(1, "A", review=4)
        self.data.add(2, "SameReview", bad=True, review=5)
        self.data.add(3, "Late", bad=True, review=6)
        undated = self.data.add(4, "Undated", bad=True)
        self.review(undated, reviewed_on=None)
        self.data.add(5, "Peer", bad=True)
        target = self.data.add(5, "T")
        for before in ("2026-11-06", None):
            with self.subTest(before=before):
                rows = self.trials(before)
                self.assertEqual(rows[target]["train_ids"], [good])
                self.assertEqual(rows[target]["blocked_by"], [])
                if before:
                    self.assertNotIn(undated, set(rows))

    def test_historical_replay_cannot_revive_retired_pending_or_changed_records(self):
        source = self.data.add(1, "A")
        for i, change in enumerate(
            (dict(state="retired"), dict(state="pending"), dict(sha256=digest("changed"))), 2
        ):
            key = self.data.add(i, f"Bad{i}", bad=True)
            self.review(key, review_by="2026-11-10", **change)
        target = self.data.add(5, "T")
        for before in ("2026-11-07", None):
            rows = self.trials(before)
            self.assertEqual(set(rows), {source, target})
            self.assertEqual(rows[target]["train_ids"], [source])
            self.assertEqual(rows[target]["blocked_by"], [])

    def test_future_cutoff_cannot_use_tomorrows_approval_or_expire_todays_target(self):
        current = self.data.add(1, "A")
        future = self.data.add(2, "B")
        self.review(current, review_by="2026-12-30")
        self.review(future, reviewed_on="2026-12-31")
        self.assertEqual(set(self.trials("2027-01-05")), {current})
        self.assertEqual(set(self.trials()), {current})

    def test_grouped_review_cannot_precede_child_event_or_outlive_child_approval(self):
        source = self.data.add(1, "Parent", bad=True)
        child = self.data.add(4, "Child", review=2)
        same = self.data.add(4, "Same", review=8)
        last = self.data.add(5, "Last", review=8)
        after = self.data.add(6, "After", review=8)
        self.review(source, related=[child])
        self.review(child, state="declined", covered_by=source, review_by="2026-11-05")
        rows = self.trials()
        self.assertEqual(set(rows), {same, last, after})
        self.assertEqual(rows[same]["blocked_by"], [])
        self.assertEqual(rows[last]["blocked_by"], [source])
        self.assertEqual(rows[after]["blocked_by"], [])
        self.review(child, reviewed_on="2026-11-05")
        self.assertEqual(self.trials()[last]["blocked_by"], [])

    def test_expired_training_source_cannot_be_free_in_a_paid_prefix(self):
        source = self.data.add(1, "A", implementation="active")
        target = self.data.add(4, "T", implementation="active")
        self.review(source, review_by="2026-11-04")
        report = self.data.report(
            before="2026-11-13", accounting=self.data.account(target), budget_card_ns=40 * 10**9
        )
        self.assertEqual(report["review_as_of"], "2026-11-12")
        self.assertEqual(report["trials"][0]["train_ids"], [source])
        self.assertTrue(report["trials"][0]["attempts"]["calibrated"])
        paid = report["budget"]
        self.assertEqual(paid["stop"], "unpaid_history")
        self.assertEqual(paid["first_excluded"], target)
        self.assertEqual(paid["spent_card_ns"], 0)
        self.assertEqual(paid["common"]["count"], 0)

    def test_live_prior_must_be_valid_now_and_through_the_plan_day(self):
        source = self.data.add(1, "A")
        target = self.data.add(4, "T", pending=True)
        self.review(source, review_by="2026-11-04")
        self.assertFalse(self.live(target, "2026-11-04"))
        self.assertFalse(self.live(target))
        self.review(source, review_by="2026-12-30")
        self.assertTrue(self.live(target))
        self.assertTrue(self.live(target, "2026-12-30"))
        self.assertFalse(self.live(target, "2026-12-31"))
        self.review(source, reviewed_on="2026-12-31", review_by="2027-01-05")
        self.assertFalse(self.live(target, "2027-01-02"))


if __name__ == "__main__":
    unittest.main()
