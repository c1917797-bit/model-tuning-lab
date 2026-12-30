"""Chronological risk replay on disposable ledgers and synthetic card clocks."""

import unittest

import switch_transfer_comparison_cases as comparison


LEASE = comparison.paid.LEASE


class TransferRiskReplay(unittest.TestCase):
    def history(self, *, last_ms=100, last_name="T"):
        fixture = comparison.TransferComparison()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        noisy = fixture.source(1, "U", kind="noisy")
        steady = fixture.source(2, "S")
        # The display name, hardware and workload stay fixed across revisions.
        # Different weight indexes and payloads prevent an exact-history match.
        fx = fixture.fx
        self.ids = [
            fx.add(day, "T", weight=rev, payload=rev, ms=200)
            for day, rev in enumerate("ABC", start=3)
        ]
        self.ids.append(fx.add(6, last_name, weight="D", payload="D", ms=last_ms))
        self.data = fx.data
        self.account = self.data.account(noisy, steady, *self.ids)
        for day, key in enumerate([noisy, steady, *self.ids], start=1):
            self.account["reviews"][key]["reviewed_on"] = f"2026-11-{day:02d}"

    def replay(self, limit=6 * LEASE):
        return self.data.report(
            before="2026-11-13",
            accounting=self.account,
            budget_card_ns=limit,
            audit_added_risk=True,
        )["budget"]

    def test_requires_an_explicit_budget_and_opt_in(self):
        self.history()
        normal = self.data.report(
            before="2026-11-13", accounting=self.account, budget_card_ns=6 * LEASE
        )
        self.assertNotIn("added_risk", normal["budget"])
        self.assertEqual(normal["budget"]["review_comparison"]["added"]["attempts"], 4)
        with self.assertRaises(ValueError):
            self.data.report(before="2026-11-13", accounting=self.account, audit_added_risk=True)

    def test_target_outcome_and_tariff_never_enter_its_own_warning(self):
        self.history()
        last = self.ids[-1]
        result = self.replay()
        self.assertEqual(result["spent_card_ns"], 6 * LEASE)
        self.assertEqual(result["history_spent_card_ns"], 2 * LEASE)
        risk = result["added_risk"]
        self.assertEqual(set(risk["decisions"]), set(self.ids))
        decision = risk["decisions"][last]
        self.assertEqual(decision["status"], "high_risk")
        self.assertCountEqual(decision["prior_ids"], self.ids[:-1])
        self.assertEqual(decision["checkpoints"], 3)
        for key in self.ids[:-1]:
            self.assertEqual(risk["decisions"][key]["status"], "insufficient_history")
        policies = risk["policies"]
        for key, attempts in (("follow", 4), ("hold_high_risk", 3), ("abstain", 0)):
            row = policies[key]
            failures = min(attempts, 3)
            self.assertEqual(row["attempts"], attempts)
            self.assertEqual(row["withheld"], 4 - attempts)
            self.assertEqual(row["negative_transfers"], failures)
            self.assertEqual(row["negative_transfer_card_ns"], failures * LEASE)
            self.assertEqual(row["withheld_negative_card_ns"], (3 - failures) * LEASE)
            self.assertEqual(row["missed_positive"], int(attempts < 4))
            self.assertEqual(set(row["missed_gains"]), {last} if attempts < 4 else set())
            if attempts < 4:
                self.assertAlmostEqual(row["missed_gains"][last], 0.6)

        # Vary only the held-out outcome, then only its independently reviewed bill.
        self.history(last_ms=200)
        for multiplier in (1, 2):
            entry = self.account["entries"][-1]
            events = entry["reservation"]["events"]
            events[2]["ns"] = events[1]["ns"] + multiplier * LEASE // events[1]["cards"]
            events[3]["ns"] = events[2]["ns"] + comparison.SECOND
            self.account["reviews"][last]["sha256"] = comparison.digest(entry)
            budget = self.replay((5 + multiplier) * LEASE)
            audit = budget["added_risk"]
            self.assertEqual(audit["decisions"][last], decision)
            self.assertEqual(budget["spent_card_ns"], (5 + multiplier) * LEASE)
            for key, attempts in (("follow", 4), ("hold_high_risk", 3), ("abstain", 0)):
                row = audit["policies"][key]
                self.assertEqual(row["attempts"], attempts)
                self.assertEqual(row["negative_transfers"], attempts)
                followed = (3 + multiplier) if attempts == 4 else attempts
                self.assertEqual(row["negative_transfer_card_ns"], followed * LEASE)
                self.assertEqual(
                    row["withheld_negative_card_ns"], (3 + multiplier - followed) * LEASE
                )
                self.assertEqual(row["missed_positive"], 0)
                self.assertEqual(row["missed_gains"], {})

    def test_one_tick_short_excludes_unpaid_target_from_every_policy(self):
        self.history()
        result = self.replay(6 * LEASE - 1)
        self.assertEqual(result["shortfall_card_ns"], 1)
        self.assertEqual(result["first_excluded"], self.ids[-1])
        risk = result["added_risk"]
        self.assertEqual(set(risk["decisions"]), set(self.ids[:3]))
        for row in risk["policies"].values():
            self.assertEqual(row["attempts"] + row["withheld"], 3)
            self.assertEqual(
                row["negative_transfer_card_ns"] + row["withheld_negative_card_ns"], 3 * LEASE
            )
            self.assertEqual(row["missed_gains"], {})

    def test_same_day_or_later_cost_review_cannot_predict_the_next_revision(self):
        self.history()
        for day in ("2026-11-06", "2026-11-07"):
            with self.subTest(reviewed_on=day):
                self.account["reviews"][self.ids[2]]["reviewed_on"] = day
                result = self.replay()
                self.assertEqual(result["spent_card_ns"], 6 * LEASE)
                decision = result["added_risk"]["decisions"][self.ids[-1]]
                self.assertEqual(decision["status"], "insufficient_history")
                self.assertCountEqual(decision["prior_ids"], self.ids[:2])
                self.assertEqual(decision["checkpoints"], 2)

    def test_cross_model_veto_is_outside_the_added_cohort(self):
        self.history(last_name="Other")
        result = self.replay()
        self.assertEqual(result["spent_card_ns"], 6 * LEASE)
        self.assertEqual(result["eligibility"]["abstentions"]["negative_veto"], 1)
        risk = result["added_risk"]
        self.assertEqual(set(risk["decisions"]), set(self.ids[:3]))
        self.assertEqual(risk["policies"]["follow"]["attempts"], 3)
        self.assertEqual(risk["policies"]["abstain"]["missed_positive"], 0)
