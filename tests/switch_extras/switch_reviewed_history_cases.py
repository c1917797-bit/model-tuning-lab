"""Audit only archived summaries. Deliberately invalid copies stay in a private local root."""

from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_reviewed_history as reviewed


class Clock(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 30)


class ReviewedHistory(unittest.TestCase):
    def setUp(self):
        timing = patch.object(reviewed.memory, "date", Clock)
        timing.start()
        self.addCleanup(timing.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.records = self.root / ".agents" / "experiments"
        self.records.mkdir(parents=True)
        self.ledger = self.root / reviewed.memory.lesson_review.LEDGER
        entries = json.loads(
            (reviewed.ROOT / reviewed.memory.lesson_review.LEDGER).read_text(encoding="utf-8")
        )
        self.index = {}
        for key, _, _ in reviewed.RECORDS.values():
            self.index[key] = entries[key]
            path = self.records / (key + ".yaml")
            path.write_bytes((reviewed.ROOT / ".agents" / "experiments" / path.name).read_bytes())
        self.ledger.write_text(json.dumps(self.index), encoding="utf-8")
        skills = {s for entry in self.index.values() for s in entry["skills"]}
        (self.records.parent / "skills.registry.yaml").write_text(
            json.dumps(dict(skills=[dict(id=s, status="stable") for s in sorted(skills)])),
            encoding="utf-8",
        )

    def change(self, name, edit, refresh=True):
        key = reviewed.RECORDS[name][0]
        path = self.records / (key + ".yaml")
        text = (reviewed.ROOT / ".agents" / "experiments" / path.name).read_text(encoding="utf-8")
        value = reviewed.memory.lessons.mapping(text, key)
        edit(value)
        changed = json.dumps(value)
        path.write_text(changed, encoding="utf-8")
        if refresh:
            self.index[key]["sha256"] = hashlib.sha256(changed.encode()).hexdigest()
            self.ledger.write_text(json.dumps(self.index), encoding="utf-8")

    def test_exact_paired_mean_reconstruction_and_unrecoverable_aggregates(self):
        report = reviewed.audit(self.root)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        rebuilt = report["rebuild"]
        self.assertEqual(rebuilt["active_card_ns_estimate"], 2054665295848)
        self.assertEqual(rebuilt["active_card_ns_lower_estimate"], 2054665295768)
        self.assertAlmostEqual(rebuilt["recomputed_pooled_gain_pct"], 36.934291276419316)
        self.assertEqual(sum(r["pairs"] for r in rebuilt["workloads"]), 20)
        for group in rebuilt["workloads"]:
            self.assertAlmostEqual(
                group["reported_gain_pct"], group["recomputed_gain_pct"], places=6
            )
        self.assertIsNone(report["stable30"]["recomputed_pooled_gain_pct"])
        self.assertEqual(len(report["stable30"]["boundaries"]), 7)
        self.assertFalse(report["service_training"])
        self.assertFalse(report["query_rewrite_measured"])
        for name in ("stable30", "rebuild", "row_cut"):
            self.assertFalse(report[name]["dated"])
            self.assertIsNone(report[name]["available"])
            self.assertTrue(report[name]["evidence_sha256"])

    def test_screening_is_not_a_service_label(self):
        r = reviewed.audit(self.root)
        e = r["engine"]
        self.assertEqual(e["available"], "2026-12-29")
        self.assertEqual([x["batch"] for x in e["source"]], [2, 4, 8])
        self.assertEqual([x["batch"] for x in e["target"]], [4, 8])
        self.assertEqual(e["total_card_seconds"], 1532)
        self.assertEqual(e["decision"], "inconclusive")
        self.assertEqual(e["scope"], "screening_only")
        self.assertAlmostEqual(e["target"][1]["gain"], 4.091450789602229)
        self.assertEqual(r["row_cut"]["target_runs"], 0)
        self.assertEqual(len(r["row_cut"]["rejected"]), 6)
        self.assertFalse(r["row_cut"]["matched"])

    def test_drift_rejected_before_derivation(self):
        self.change("rebuild", lambda a: a["results"]["steady"].update(pairs=19), False)
        with self.assertRaises(ValueError):
            reviewed.audit(self.root)

    def test_inconsistent_means_pool_floor_and_boundaries(self):
        for edit in (
            lambda s: s["workloads"]["b4s"].update(candidate_mean_ms=1145.7),
            lambda s: s.update(pooled_gain_pct=36.934290),
            lambda s: s["workloads"]["b8b"].update(pairs=5),
            lambda s: s["workloads"]["b8b"].update(floor_pct=29.99),
        ):
            self.change("rebuild", lambda a: edit(a["results"]["steady"]))
            with self.assertRaises(ValueError):
                reviewed.audit(self.root)
        self.change("rebuild", lambda a: None)
        self.change("stable30", lambda a: a["results"]["boundary"].pop())
        with self.assertRaises(ValueError):
            reviewed.audit(self.root)

    def test_equal_totals_do_not_hide_swapped_coverage_or_reused_timing(self):
        def swap_coverage(a):
            w = a["results"]["steady"]["workloads"]
            w["b4s"]["compared_tokens"], w["b4b"]["compared_tokens"] = 11264, 480

        def reuse_timing(a):
            w = a["results"]["steady"]["workloads"]
            w["b8s"]["timing_sha256"] = w["b4s"]["timing_sha256"]

        for edit in (swap_coverage, reuse_timing):
            self.change("rebuild", edit)
            with self.assertRaises(ValueError):
                reviewed.audit(self.root)
        self.change("rebuild", lambda a: None)
        self.change("stable30", lambda a: a["results"]["boundary"][0].update(reason=""))
        with self.assertRaises(ValueError):
            reviewed.audit(self.root)

    def test_reject_contradictory_transfer_or_negative_results(self):
        for edit in (
            lambda a: a["environment"].update(target=a["environment"]["source"]),
            lambda a: a["environment"]["runtime_topology"].update(tp=2),
            lambda a: a["results"]["feedback"][0].update(gain=0.1),
            lambda a: a["results"]["paired_medians_s"]["source"][0].update(matched=False),
            lambda a: a["results"]["resources"].update(npu_seconds=1000),
            lambda a: a["results"].update(plan_sha256="0" * 64),
        ):
            self.change("engine", edit)
            with self.assertRaises(ValueError):
                reviewed.audit(self.root)
        self.change("engine", lambda a: None)
        self.change("row_cut", lambda a: a["results"]["boundary"].update(target_runs=1))
        with self.assertRaises(ValueError):
            reviewed.audit(self.root)


if __name__ == "__main__":
    unittest.main()
