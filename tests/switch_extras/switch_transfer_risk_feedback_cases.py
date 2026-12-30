"""What can be replayed after a hypothetical refusal removes a future label?"""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_transfer_comparison_cases as fixtures

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_transfer_risk as risk


LEASE = fixtures.paid.LEASE
digest = fixtures.digest


class Feedback(unittest.TestCase):
    def scenario(self, *, extra=False, unmatched=False):
        f = fixtures.TransferComparison()
        f.setUp()
        self.addCleanup(f.doCleanups)
        source = [f.source(1, "U", kind="noisy"), f.source(2, "S")]
        data = f.fx.data
        reviews = json.loads(data.f.ledger.read_text())
        for item in reviews.values():
            item["review_by"] = "2026-11-10"
        data.f.ledger.write_text(json.dumps(reviews))
        ids = [
            f.fx.add(
                i, "T", weight=rev, payload=rev, ms=100 if i == 6 else 200, bad=unmatched and i == 6
            )
            for i, rev in enumerate("ABCDE", start=3)
        ]
        if extra:
            ids.append(f.fx.add(8, "Other", payload="Other"))
        account = data.account(*source, *ids)
        for day, key in enumerate([*source, *ids], start=1):
            account["reviews"][key]["reviewed_on"] = f"2026-11-{day:02d}"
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
