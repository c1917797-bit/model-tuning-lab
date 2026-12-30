"""What can be replayed after a hypothetical refusal removes a future label?"""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_transfer_comparison_cases as fixtures

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_joint_holdout as replay_engine
    import switch_transfer_risk as risk


LEASE = fixtures.paid.LEASE
digest = fixtures.digest


class Feedback(unittest.TestCase):
    def scenario(
        self,
        *,
        extra=False,
        unmatched=False,
        repeat=False,
        late_source=False,
        last_ms=200,
        veto=False,
    ):
        f = fixtures.TransferComparison()
        f.setUp()
        self.addCleanup(f.doCleanups)
        source = [f.source(1, "U", kind="noisy"), f.source(2, "S")]
        data = f.fx.data
        reviews = json.loads(data.f.ledger.read_text())
        for item in reviews.values():
            item["review_by"] = "2026-11-10"
        data.f.ledger.write_text(json.dumps(reviews))
        ids = []
        for i, rev in enumerate("ABCDD" if repeat or veto else "ABCDE", start=3):
            ids.append(
                f.fx.add(
                    i,
                    "T",
                    weight=rev,
                    payload=rev,
                    ms={6: 200 if veto else 100, 7: last_ms}.get(i, 200),
                    bad=unmatched and i == 6,
                    transition=digest(["review", rev]) if repeat else None,
                )
            )
        if extra:
            ids.append(f.fx.add(8, "Other", payload="Other"))
        account = data.account(*source, *ids)
        for day, key in enumerate([*source, *ids], start=1):
            account["reviews"][key]["reviewed_on"] = f"2026-11-{day:02d}"
        if late_source:
            # Delay S's bill, keeping all three negative observations visible on 11/06.
            account["reviews"][source[1]]["reviewed_on"] = "2026-11-08"
        # The fourth added target took twice as long as each of the others.
        fourth = account["entries"][5]
        for event in fourth["reservation"]["events"][2:]:
            event["ns"] += 5 * fixtures.SECOND
        account["reviews"][ids[3]]["sha256"] = digest(fourth)
        limit = (len(ids) + 3) * LEASE
        opts = dict(before="2026-11-13", accounting=account, budget_card_ns=limit)
        normal = data.report(**opts)
        audited = data.report(**opts, audit_added_risk=True)
        detail = audited["budget"].pop("added_risk")
        self.assertEqual(normal, audited)
        self.assertEqual(normal["budget"]["spent_card_ns"], limit)
        return detail, ids

    def test_masking_a_success_changes_the_next_warning_without_a_refund(self):
        report, ids = self.scenario()
        fourth, fifth = ids[3:]
        original = report["decisions"][fifth]
        self.assertEqual(original["status"], "concentrated")
        self.assertEqual(original["min_leave_one_out_ratio"], [1, 2])
        self.assertEqual(original["card_ns"], 5 * LEASE)
        masked = report["feedback_sensitivity"]
        self.assertEqual(masked["changed_actions"], [fifth])
        self.assertIsNone(masked["first_dependency_conflict"])
        self.assertIsNone(masked["reforecast"])
        self.assertEqual(masked["decisions"][fifth]["prior_ids"], ids[:3])
        self.assertEqual(masked["decisions"][fifth]["status"], "high_risk")
        for policy in [*report["policies"].values(), masked["policy"]]:
            self.assertEqual(policy["attempt_card_ns"] + policy["withheld_card_ns"], 6 * LEASE)
        self.assertEqual(masked["policy"]["withheld_negative_card_ns"], LEASE)
        self.assertAlmostEqual(masked["policy"]["missed_gains"][fourth], 0.6)
        self.assertEqual(report["policies"]["hold_high_risk"]["withheld_negative_card_ns"], 0)

    def test_missing_dependency_even_on_an_original_veto_stops_the_alternative(self):
        report, ids = self.scenario(extra=True)
        masked = report["feedback_sensitivity"]
        self.assertNotIn(ids[-1], report["decisions"])
        self.assertEqual(
            masked["first_dependency_conflict"], dict(target=ids[-1], missing_sources=ids[3:5])
        )
        self.assertIsNone(masked["policy"])
        self.assertEqual(report["policies"]["follow"]["attempts"], 5)
        replay = masked["reforecast"]
        self.assertEqual(replay["status"], "replayed")
        self.assertEqual(replay["target"], ids[-1])
        self.assertIs(replay["recommendation_changed"], False)
        self.assertIsNone(replay["counterfactual_gain"])
        self.assertCountEqual(replay["original"]["blocked_by"], [*ids[:3], ids[4]])
        self.assertCountEqual(replay["alternative"]["blocked_by"], ids[:3])
        for name in ("original", "alternative"):
            self.assertEqual(replay[name]["abstention"], "negative_veto")
            self.assertFalse(replay[name]["attempts"]["calibrated"])

    def test_masking_the_only_exact_repeat_restores_the_calibrated_recommendation(self):
        report, ids = self.scenario(repeat=True)
        fourth, fifth = ids[3:]
        masked = report["feedback_sensitivity"]
        self.assertEqual(masked["decisions"][fourth]["status"], "high_risk")
        self.assertEqual(
            masked["first_dependency_conflict"], dict(target=fifth, missing_sources=[fourth])
        )
        self.assertIsNone(masked["policy"])
        replay = masked["reforecast"]
        self.assertEqual(replay["status"], "replayed")
        self.assertEqual(replay["target"], fifth)
        self.assertIs(replay["recommendation_changed"], True)
        self.assertIsNone(replay["counterfactual_gain"])
        original, alternative = replay["original"], replay["alternative"]
        self.assertEqual(original["abstention"], "exact_history")
        self.assertEqual(original["exact_ids"], [fourth])
        self.assertEqual(original["blocked_by"], [])
        self.assertFalse(original["attempts"]["calibrated"])
        self.assertIsNone(original["predictions"]["calibrated"])
        self.assertEqual(alternative["exact_ids"], [])
        self.assertEqual(alternative["blocked_by"], [])
        self.assertIsNone(alternative["abstention"])
        self.assertEqual(alternative["train_ids"], ["exp-20261102-s"])
        self.assertTrue(alternative["attempts"]["calibrated"])
        self.assertGreater(alternative["predictions"]["calibrated"], 0)
        self.assertEqual(replay["alternative_risk"]["status"], "high_risk")
        self.assertEqual(replay["alternative_risk"]["prior_ids"], ids[:3])

    def test_late_or_same_day_source_bill_prevents_a_reforecast(self):
        for args in (dict(repeat=True), dict(extra=True)):
            with self.subTest(**args):
                report, ids = self.scenario(late_source=True, **args)
                masked = report["feedback_sensitivity"]
                self.assertIsNone(masked["policy"])
                replay = masked["reforecast"]
                self.assertEqual(replay["target"], ids[-1])
                self.assertEqual(replay["status"], "cost_not_visible")
                self.assertIsNone(replay["recommendation_changed"])
                self.assertIsNone(replay["alternative"])
                self.assertIsNone(replay["counterfactual_gain"])

    def test_masking_a_failed_revision_does_not_erase_the_original_target_veto(self):
        report, ids = self.scenario(veto=True)
        masked = report["feedback_sensitivity"]
        replay = masked["reforecast"]
        self.assertIsNone(masked["policy"])
        self.assertEqual(replay["status"], "replayed")
        self.assertEqual(replay["target"], ids[4])
        self.assertIs(replay["recommendation_changed"], True)
        self.assertIsNone(replay["counterfactual_gain"])
        original, alternative = replay["original"], replay["alternative"]
        self.assertEqual(original["abstention"], "negative_veto")
        self.assertEqual(original["blocked_by"], [ids[3]])
        self.assertEqual(original["target_vetoes"], [ids[3]])
        self.assertEqual(original["exact_ids"], [])
        self.assertEqual(alternative["target_vetoes"], [])
        self.assertEqual(alternative["blocked_by"], [])
        self.assertTrue(alternative["attempts"]["calibrated"])
        self.assertEqual(replay["alternative_risk"]["status"], "high_risk")
        self.assertEqual(replay["alternative_risk"]["prior_ids"], ids[:3])
        self.assertEqual(report["policies"]["follow"]["negative_transfer_card_ns"], 5 * LEASE)

    def test_target_outcome_cannot_affect_either_forecast(self):
        failure, _ = self.scenario(repeat=True, last_ms=200)
        success, _ = self.scenario(repeat=True, last_ms=120)
        expected = failure["feedback_sensitivity"]["reforecast"]
        self.assertIs(expected["recommendation_changed"], True)
        self.assertEqual(success["feedback_sensitivity"]["reforecast"], expected)

    def test_conflict_requires_the_original_forecast_and_its_own_paid_inputs(self):
        run = replay_engine._reforecast
        with patch.object(replay_engine, "_reforecast", wraps=run) as observed:
            _, ids = self.scenario(repeat=True, extra=True)
        observed.assert_called_once()
        conflict, prefix, archive, budget, reviews, predict = observed.call_args.args
        self.assertEqual(conflict["target"], ids[4])
        visits = []

        def altered(records, *query):
            visits.append([r["id"] for r in records])
            return dict(predict(records, *query), exact_ids=[])

        with patch.object(
            sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]
        ):
            step = run(conflict, prefix, archive, budget, reviews, altered)
        self.assertEqual(visits, [["exp-20261101-u", "exp-20261102-s", ids[3]]])
        self.assertEqual(step["status"], "baseline_mismatch")
        self.assertIsNone(step["alternative"])
        self.assertIsNone(step["recommendation_changed"])
        # A paid lease in the final report can still arrive too late here.
        delayed = dict(budget["history_first_used_by"])
        delayed["exp-20261102-s"] = ids[5]
        with self.assertRaisesRegex(ValueError, "unpaid"):
            run(
                conflict,
                prefix,
                archive,
                dict(budget, history_first_used_by=delayed),
                reviews,
                altered,
            )
        stale = deepcopy(archive)
        stale[ids[3]]["available"] = stale[ids[4]]["date"]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            run(conflict, prefix, stale, budget, reviews, altered)
        self.assertEqual(len(visits), 1)

    def test_quality_mismatch_has_cost_but_no_missed_gain(self):
        report, ids = self.scenario(unmatched=True)
        policy = report["policies"]["hold_high_risk"]
        self.assertEqual(policy["withheld_unmatched"], 1)
        self.assertEqual(policy["withheld_negative_card_ns"], 3 * LEASE)
        self.assertEqual(policy["missed_gains"], {})
        self.assertNotIn(ids[3], report["feedback_sensitivity"]["decisions"][ids[4]]["prior_ids"])


class RiskScope(unittest.TestCase):
    def setUp(self):
        self.archive, self.ledger, self.charged, self.rows = {}, {}, {}, []
        for i, key in enumerate(["U", "S", "A", "B", "C", "T"], 1):
            day = f"2026-11-{i:02d}"
            record = dict(
                environment=dict(
                    architecture="test", framework="runtime", dtype="bf16", structure={}
                ),
                protocol=dict(weights_sha256=digest(key), workloads=[1], control={}, treatment={}),
            )
            self.archive[key] = dict(
                record=record,
                sha256=digest(record),
                dated=True,
                date=day,
                available=day,
                review_by="2026-11-06",
            )
            if i > 2:
                approval = dict(state="adopted", reviewed_on=day, review_by="2026-11-06")
                self.ledger[key] = approval
                self.charged[key] = LEASE
                self.rows.append(
                    dict(
                        id=key,
                        date=day,
                        cost=dict(review_sha256=digest(approval)),
                        held_sources={"U": "source_review"},
                        candidate_ids=["U", "S"],
                        unsafe_or_unprofitable=True,
                        gain=None,
                    )
                )

    def last(self, archive=None):
        out = risk.audit(
            self.rows,
            archive or self.archive,
            self.ledger,
            self.charged,
            {r["id"]: {"U", "S"} for r in self.rows},
        )
        return out["decisions"]["T"]

    def test_approval_and_expiry_are_checked_on_both_clocks(self):
        self.assertEqual(self.last()["status"], "high_risk")
        for field, value in (
            ("available", "2026-11-06"),
            ("review_by", "2026-11-05"),
            ("dated", False),
            ("date", "2026-11-06"),
        ):
            archive = deepcopy(self.archive)
            archive["A"][field] = value
            self.assertEqual(self.last(archive)["prior_ids"], ["B", "C"])
        self.ledger["B"]["review_by"] = "2026-11-05"
        self.rows[1]["cost"]["review_sha256"] = digest(self.ledger["B"])
        self.assertEqual(self.last()["prior_ids"], ["A", "C"])

    def test_checkpoint_alias_index_only_and_self_dependent_source(self):
        self.archive["T"]["record"]["protocol"]["weights_sha256"] = digest("A")
        self.assertEqual(self.last()["prior_ids"], ["B", "C"])
        self.archive["T"]["record"]["protocol"]["weights_sha256"] = digest("S")
        self.assertEqual(self.last()["status"], "unverified_identity")
        p = self.archive["T"]["record"]["protocol"]
        p["weight_index_sha256"] = p.pop("weights_sha256")
        self.assertEqual(self.last()["status"], "unverified_identity")

    def test_scope_and_source_receipt_identity(self):
        expected = self.last()
        self.rows[-1]["candidate_ids"].reverse()
        self.assertEqual(self.last(), expected)
        for field in (
            "control",
            "treatment",
            "hardware",
            "workloads",
            "traffic",
            "dominant",
            "references",
            "runtime_sha256",
            "pipeline",
            "implementation_sha256",
        ):
            archive = deepcopy(self.archive)
            archive["T"]["record"]["protocol"][field] = digest("different")
            self.assertEqual(self.last(archive)["prior_ids"], [], field)
        self.archive["other"] = dict(self.archive["S"], sha256=digest("new receipt"))
        self.rows[-1]["candidate_ids"] = ["U", "other"]
        self.assertEqual(self.last()["prior_ids"], [])


if __name__ == "__main__":
    unittest.main()
