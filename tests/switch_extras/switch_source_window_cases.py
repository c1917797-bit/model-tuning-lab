"""Verify single-shape operator evidence against the synthetic four-rank capture."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / "examples" / "switch_profile" / "compute"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_attribution
    import switch_profile
    import switch_traffic
finally:
    sys.path.pop(0)


class SourceWindowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = switch_profile.analyze(CAPTURE, expected_ranks=4)
        self.doc = switch_attribution.fixture(self.profile)

    def attribute(self, doc):
        path = self.root / "events.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return switch_attribution.attribute(self.profile, path)

    def opportunity(self, doc):
        return switch_traffic.opportunity(
            dict(self.profile, attribution=self.attribute(doc)), {"wall_speedup_goal": 2.0}
        )

    def reload_capture(self, csv, *, steps=True):
        (self.root / "kernel_details.csv").write_text(csv, encoding="utf-8")
        if steps:
            (self.root / "steps.csv").write_bytes((CAPTURE / "steps.csv").read_bytes())
        self.profile = switch_profile.analyze(self.root, expected_ranks=4)
        self.doc["profile_sha256"] = self.profile["evidence_sha256"]

    def test_complete_source_with_or_without_explicit_phases(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                doc = deepcopy(self.doc)
                if explicit:
                    for e in doc["events"]:
                        if e["kind"] == "compute":
                            e["phase"] = "prefill" if e["start_ns"] < 100000 else "decode"
                doc["events"].reverse()
                result = self.opportunity(doc)
                self.assertEqual(result["source"]["calls"], 8)
                self.assertEqual(result["exposed"], 0.625)
                self.assertEqual(result["removable_upper"], 0.43)
                self.assertAlmostEqual(result["ceiling"], 200 / 114)
                self.assertTrue(result["cannot_reach"])

    def test_redistribution_must_not_flip_the_twofold_goal(self):
        # Formerly these four end times moved the ceiling from 200/114 to 200/95.
        delta = {"f0": 7000, "ff0": -7000, "f1": -12000, "ff1": 12000}
        totals = [0] * 4
        for e in self.doc["events"]:
            if e["kind"] == "compute":
                e["end_ns"] += delta.get(e["id"], 0)
                totals[e["rank"]] += e["end_ns"] - e["start_ns"]
        self.assertEqual(totals, [125000] * 4)
        with self.assertRaises(ValueError):
            self.opportunity(self.doc)

    def test_missing_shifted_relabelled_or_compressed_event(self):
        for change in ("window", "missing", "shift", "phase", "compress"):
            with self.subTest(change=change):
                doc = deepcopy(self.doc)
                events = {e["id"]: e for e in doc["events"]}
                first = events["f0"]
                if change == "window":
                    doc["span_ns"] += 1
                elif change == "missing":
                    doc["events"].remove(first)
                    events["m0"]["deps"].remove("f0")
                elif change == "shift":
                    first["start_ns"] += 1
                    first["end_ns"] += 1
                elif change == "phase":
                    for e in doc["events"]:
                        if e["kind"] == "compute":
                            e["phase"] = "decode" if e["start_ns"] < 100000 else "prefill"
                else:
                    first.update(start_ns=0, end_ns=1, deps=[])
                    doc.update(span_ns=1, events=[first])
                with self.assertRaises(ValueError):
                    self.attribute(doc)

    def test_swap_rank_ownership_preserving_every_rank_total_and_global_intervals(self):
        csv = (CAPTURE / "kernel_details.csv").read_text(encoding="utf-8")
        self.reload_capture(csv.replace("AI_VECTOR_CORE,10,65,", "AI_VECTOR_CORE,11,65,", 1))
        events = {e["id"]: e for e in self.doc["events"]}
        events["f0"].update(start_ns=11000, end_ns=76000)
        self.assertEqual(self.attribute(self.doc)["source_map"][0]["calls"], 8)
        events["f0"]["rank"], events["f1"]["rank"] = 1, 0
        with self.assertRaises(ValueError):
            self.attribute(self.doc)

    def test_observed_span_is_not_an_explicit_window(self):
        self.reload_capture(
            (CAPTURE / "kernel_details.csv").read_text(encoding="utf-8"), steps=False
        )
        self.doc["span_ns"] = 190000
        self.assertIn("observed_span_without_step_boundaries", self.profile["warnings"])
        with self.assertRaises(ValueError):
            self.attribute(self.doc)

    def test_partial_dag_without_source_cannot_claim_an_operator_opportunity(self):
        first = next(e for e in self.doc["events"] if e["id"] == "f0")
        first["deps"] = []
        self.doc.update(events=[first], sources=[])
        result = self.attribute(self.doc)
        self.assertEqual(result["critical_ns"], 65000)
        self.assertEqual(result["source_map"], [])
        self.assertFalse(self.opportunity(self.doc)["known"])


if __name__ == "__main__":
    unittest.main()
