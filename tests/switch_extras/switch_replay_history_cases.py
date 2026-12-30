"""Audit only the six JSON summaries. Never load a model or follow archived paths."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_replay_history as hist


class ReplayHistory(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / hist.FOLDER
        self.archive.mkdir(parents=True)
        for suffix in ("", "-b40960"):
            for role in ("experiment", "evidence", "decision"):
                file = role + "-" + hist.FILE + suffix + ".json"
                (self.archive / file).write_bytes((hist.ROOT / hist.FOLDER / file).read_bytes())

    def reject(self, role, edit, *, old=False):
        file = self.archive / (role + "-" + hist.FILE + ("" if old else "-b40960") + ".json")
        raw = file.read_bytes()
        doc = json.loads(raw.decode("utf-8-sig"))
        edit(doc)
        file.write_text(json.dumps(doc), encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                hist.audit(self.root)
        finally:
            file.write_bytes(raw)

    def test_run_costs_and_conditional_summary_only(self):
        doc = hist.audit(self.root)
        self.assertEqual(doc, json.loads(json.dumps(doc, allow_nan=False)))
        self.assertFalse(
            doc["service_training"] or doc["quality_accepted"] or doc["device_requested"]
        )
        self.assertIsNone(doc["reviewed_on"])
        self.assertEqual(doc["workload"]["minimum_physical_replay_tokens"], 16392)
        old, new = (doc["panels"][key] for key in ("16384", "40960"))
        self.assertFalse(old["budget_gate_passed"] or old["valid_paired_summary"])
        self.assertIsNone(old["delta_pct"])
        self.assertEqual(old["replay_budget_margin"], -8)
        self.assertEqual(old["hot_path_verified"], [False])
        self.assertEqual(old["verified_hot_requests"], 0)
        self.assertEqual(old["treatment"]["runs"][0]["successful"], 40)
        self.assertIsNone(old["baseline"]["runs"][0]["successful"])
        self.assertIsNone(old["quality"])
        self.assertEqual(old["tpot_statistic"], "mean")
        self.assertAlmostEqual(old["timed_card_seconds"], 5309.157705602236)
        self.assertTrue(new["budget_gate_passed"] and new["valid_paired_summary"])
        self.assertFalse(new["hot_path_coverage_complete"])
        self.assertEqual(new["hot_path_verified"], [True, None, None])
        self.assertIsNone(new["verified_hot_requests"])
        self.assertEqual(new["tpot_statistic"], "weighted")
        self.assertAlmostEqual(new["timed_card_seconds"], 6896.066962598823)
        self.assertAlmostEqual(new["delta_pct"]["ttft"], -43.63447512683103)
        self.assertAlmostEqual(new["delta_pct"]["output_throughput"], 36.066291634029724)
        self.assertAlmostEqual(new["quality"]["longbenchv2"]["delta_pp"], -0.26246719160104703)
        self.assertAlmostEqual(new["quality"]["gsm8k"]["delta_pp"], -0.15163002274451287)
        for panel in (old, new):
            self.assertEqual(len(panel["source_sha256"]), 3)
            for name in ("baseline", "treatment"):
                arm = panel[name]
                self.assertAlmostEqual(
                    arm["timed_card_seconds"], 4 * sum(r["duration_s"] for r in arm["runs"])
                )
                for metric, value in arm["mean"].items():
                    self.assertAlmostEqual(
                        value, sum(r[metric] for r in arm["runs"]) / len(arm["runs"])
                    )

    def test_successful_requests_are_not_replay_hits(self):
        self.reject("experiment", lambda d: d["current_target"].update(hypic_version="other"))
        self.reject("evidence", lambda d: d["treatment"].update(hot_path_verified=True), old=True)
        self.reject("evidence", lambda d: d["treatment"].update(verified_hot_requests=40), old=True)
        self.reject(
            "evidence",
            lambda d: d["treatment"]["performance"]["runs"][1].update(hot_path_verified=True),
        )
        self.reject(
            "experiment",
            lambda d: d["progress"]["treatment_performance"]["runs"][2].update(
                hot_path_verified=False
            ),
        )
        self.reject(
            "evidence", lambda d: d["treatment"]["performance"]["runs"][0].pop("hot_path_verified")
        )

    def test_synthetic_planning_reads_only_lengths_not_archived_gains(self):
        work = hist.audit(self.root)["workload"]
        with patch.object(sys, "path", [str(hist.ROOT / "scripts"), *sys.path]):
            demo = hist.compare(dict(workload=work))
            mixed = hist.example_case(dict(workload=work), mixed=True)
            import switch_space

            space = switch_space.enumerate_space(mixed)
        contract = mixed["hypic_replay"]
        self.assertEqual(contract["schema"], "switch-hypic-replay/v2")
        self.assertEqual(
            [r["path"] for r in contract["workloads"][0]["routes"]],
            ["build", "replay", "replay"] + ["bypass"] * 13,
        )
        self.assertEqual(space["hypic_replay"]["required_tokens"], [16392])
        self.assertTrue(demo["synthetic"])
        self.assertFalse(demo["measured"])
        self.assertEqual(demo["ordinary"]["budget"], 16384)
        self.assertEqual(demo["hypic"]["budget"], 16392)
        self.assertEqual(demo["hypic"]["prefilter"]["pruned"], {"replay_budget": 2})
        for key in ("ordinary", "hypic"):
            self.assertEqual(demo[key]["evaluated"], 1)

    def test_wrong_budget_identity_or_date_is_not_a_repeat(self):
        self.reject(
            "experiment", lambda d: d["performance_ruler"].update(shared_prefix_tokens=16383)
        )
        self.reject("experiment", lambda d: d["current_target"].update(tensor_parallel=2))
        self.reject("decision", lambda d: d.update(decision_id=hist.IDS[16384]))
        self.reject(
            "evidence",
            lambda d: d["configuration_evidence"].update(old_16384_baseline_not_pooled=False),
        )
        self.reject(
            "experiment", lambda d: d["outcome"].update(root_cause="budget unknown"), old=True
        )
        self.reject(
            "evidence", lambda d: d.update(last_verified_at="2026-09-06T18:00:00Z"), old=True
        )

    def test_reject_incomplete_or_inconsistent_costs_and_means(self):
        for edit in (
            lambda d: d["baseline"]["performance"]["runs"].pop(),
            lambda d: d["baseline"]["performance"]["runs"][0].update(run=True),
            lambda d: d["baseline"]["performance"]["runs"][0].update(duration_s=1),
            lambda d: d["treatment"]["performance"]["runs"][1].update(successful=39),
            lambda d: d["treatment"]["performance"]["mean"].update(tpot_weighted_ms=70),
            lambda d: d["treatment"]["performance"]["delta_pct"].update(output_throughput=37),
        ):
            self.reject("evidence", edit)
        self.reject(
            "decision", lambda d: d["historical_comparison"]["current_delta_pct"].update(duration=0)
        )
        self.reject(
            "evidence", lambda d: d["treatment"].update(output_tokens_per_second=0), old=True
        )

    def test_reject_quality_drift_or_missing_isolated_files(self):
        self.reject(
            "evidence", lambda d: d["treatment"]["quality"]["gsm8k"]["run1"].update(correct=1)
        )
        self.reject("decision", lambda d: d["quality"]["longbenchv2"].update(delta_pp=0))
        self.reject("experiment", lambda d: d["progress"]["baseline_gsm8k_run1"].update(failed=1))
        self.reject("evidence", lambda d: d["baseline"]["longbenchv2"].update(range_pp=0), old=True)
        file = self.archive / ("evidence-" + hist.FILE + ".json")
        file.write_text('{"status":1,"status":2}', encoding="utf-8")
        with self.assertRaises(ValueError):
            hist.audit(self.root)


if __name__ == "__main__":
    unittest.main()
