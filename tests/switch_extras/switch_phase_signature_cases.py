"""Synthetic msprof tasks, with independent rank clocks and explicit phase boundaries."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_attribution import attribute
    from switch_profile import analyze
finally:
    sys.path.pop(0)


class PhaseSignatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def windows(self, rows):
        (self.root / "steps.csv").write_text(
            "rank,step,start_ns,end_ns,phase\n" + rows, encoding="utf-8"
        )

    def tasks(self, rows, *, rank=None, silu=False):
        folder = self.root
        if rank is not None:
            folder = folder / f"msprof-rank{rank}"
            folder.mkdir(exist_ok=True)
        with (folder / "op_summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["Device", "OP Type", "Task Type", "Start(ns)", "Duration(ns)", "End(ns)",
                 "Input Shapes", "Input Data Types", "Synthetic"]
            )
            for start, duration, stop, width in rows:
                dims = f"{width},128;{width},128" + ("" if silu else ";128")
                writer.writerow(
                    [0, "SiluAndMul" if silu else "RmsNormGated", "AI_VECTOR_CORE",
                     start, duration, stop, dims, "FLOAT;FLOAT" + ("" if silu else ";FLOAT"), 1]
                )

    def test_prefill_and_decode_are_distinct_but_the_combined_shape_is_unknown(self):
        self.windows("0,0,0,50,prefill\n0,1,50,100,decode\n")
        for silu in (False, True):
            with self.subTest(silu=silu):
                # The input order is deliberately reversed. Decode uses an end time.
                self.tasks([(50, "-", 100, 4), (0, 50, "", 20)], silu=silu)
                report = analyze(self.root, expected_ranks=1)
                self.assertEqual(report["dominant"], "compute")
                self.assertEqual(report["hotspots"][0]["task_segments"], [2])
                self.assertIsNone(report["hotspots"][0]["shape"])
                self.assertIsNone(report["hotspots"][0]["dtype"])
                for phase, rows in (("prefill", 20), ("decode", 4)):
                    h = report["phases"][phase]["hotspots"][0]
                    self.assertEqual(h["label"], "silu_mul" if silu else "rms_norm_gated")
                    self.assertEqual((h["shape"], h["dtype"]), ([rows, 128], "float32"))

    def test_warmup_and_verify_do_not_supply_or_hide_a_measured_shape(self):
        self.windows("0,0,0,20,warmup\n0,1,20,40,prefill\n0,2,40,60,verify\n")
        self.tasks([(0, 20, "", 8), (20, 20, "", 20), (40, 20, "", 4)])
        report = analyze(self.root, expected_ranks=1)
        self.assertEqual(report["included_phases"], ["prefill"])
        self.assertEqual(report["hotspots"][0]["shape"], [20, 128])
        self.assertEqual(report["phases"]["warmup"]["hotspots"][0]["shape"], [8, 128])
        self.assertEqual(report["phases"]["verify"]["hotspots"][0]["shape"], [4, 128])
        self.tasks([(0, 20, "", 8), (20, 20, "", "bad"), (40, 20, "", 8)])
        self.assertIsNone(analyze(self.root, expected_ranks=1)["hotspots"][0]["shape"])

    def test_remapped_ranks_with_distinct_clocks_disagree_only_in_decode(self):
        self.windows(
            "0,0,0,20,prefill\n0,1,20,40,decode\n"
            "1,0,200,220,prefill\n1,1,220,240,decode\n"
        )
        self.tasks([(0, 20, "", 20), (20, 20, "", 4)], rank=0)
        self.tasks([(200, 20, "", 20), (220, 20, "", 8)], rank=1)
        report = analyze(self.root, expected_ranks=2)
        prefill = report["phases"]["prefill"]["hotspots"][0]
        self.assertEqual((prefill["ranks"], prefill["shape"]), (2, [20, 128]))
        self.assertIsNone(report["phases"]["decode"]["hotspots"][0]["shape"])
        self.assertIsNone(report["hotspots"][0]["shape"])
        self.windows("0,0,0,20,prefill\n0,1,20,40,decode\n")
        with self.assertRaisesRegex(ValueError, "inconsistent steps"):
            analyze(self.root, expected_ranks=2)

    def test_repeated_phase_conflict_does_not_spill_into_other_phases(self):
        self.windows("0,0,0,20,prefill\n0,1,20,40,prefill\n0,2,40,60,decode\n")
        self.tasks([(0, 20, "", 8), (20, 20, "", 20), (40, 20, "", 4)])
        report = analyze(self.root, expected_ranks=1)
        self.assertIsNone(report["phases"]["prefill"]["hotspots"][0]["shape"])
        self.assertEqual(report["phases"]["decode"]["hotspots"][0]["shape"], [4, 128])

    def test_crossing_boundary_keeps_timing_but_cannot_claim_a_phase_signature(self):
        self.windows("0,0,0,20,prefill\n0,1,20,40,decode\n")
        self.tasks([(0, 40, "", 8)])
        report = analyze(self.root, expected_ranks=1)
        for view in (report, *report["phases"].values()):
            self.assertEqual(view["hotspots"][0]["exclusive_fraction"], 1.0)
            self.assertIsNone(view["hotspots"][0]["shape"])

    def test_missing_time_cannot_confirm_a_shape(self):
        self.windows("0,0,0,20,prefill\n0,1,20,40,decode\n")
        self.tasks([(0, 20, "", 8), (20, 20, "", 8), ("-", 10, "", 8)])
        report = analyze(self.root, expected_ranks=1)
        for view in (report, *report["phases"].values()):
            self.assertEqual(view["dominant"], "unknown")
            self.assertIsNone(view["hotspots"][0]["shape"])

    def paired(self, *, ranks=1, shift=0):
        windows, events = "", []
        for rank in range(ranks):
            anchor = 1000 + rank * shift
            windows += (
                f"{rank},0,{anchor - 100},{anchor},warmup\n"
                f"{rank},1,{anchor},{anchor + 100},prefill\n"
                f"{rank},2,{anchor + 120},{anchor + 150},decode\n"
            )
            rows = [(anchor - 50, 20, "", 8)]
            for phase, lo, size, width in (
                ("prefill", 0, 80 - rank, 20), ("decode", 120 + rank, 20, 4)
            ):
                rows.append((anchor + lo, size, "", width))
                events.append(dict(
                    id=f"{rank}-{phase}", kind="compute", label="rms_norm_gated",
                    rank=rank, phase=phase, start_ns=lo, end_ns=lo + size,
                    deps=[] if phase == "prefill" else [f"{rank}-prefill"],
                ))
            self.tasks(rows, rank=rank)
        self.windows(windows)
        profile = analyze(self.root, expected_ranks=ranks)
        doc = dict(
            schema="switch-events/v1", synthetic=True, clock="correlated_ns",
            profile_sha256=profile["evidence_sha256"], span_ns=150, events=events,
        )
        return profile, doc

    def attribute(self, profile, doc):
        path = self.root / "events.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return attribute(profile, path)

    def test_exact_paired_timing_includes_gaps_and_checks_phase_labels(self):
        profile, doc = self.paired()
        self.assertEqual(self.attribute(profile, doc)["critical_ns"], 100)
        for change in ("duplicate", "missing", "short", "moved", "compressed", "window", "lost"):
            bad = deepcopy(doc)
            pre, dec = bad["events"]
            if change == "duplicate":
                dec["phase"] = "prefill"
            elif change == "missing":
                del pre["phase"]
            elif change == "short":
                dec["end_ns"] -= 1
            elif change == "moved":
                pre.update(start_ns=1, end_ns=81)
            elif change == "compressed":
                bad["span_ns"] = 2
                pre.update(start_ns=0, end_ns=1)
                dec.update(start_ns=1, end_ns=2)
            elif change == "window":
                bad["span_ns"] = 140
            elif change == "lost":
                bad["events"].pop()
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "phase"):
                self.attribute(profile, bad)

    def test_rank_assignment_is_checked_even_for_balanced_totals(self):
        profile, doc = self.paired(ranks=2)
        doc["events"].reverse()
        self.assertEqual(self.attribute(profile, doc)["critical_ns"], 100)
        # Swapping rank ownership preserves total counts and durations per phase
        # and per rank. Only matching each interval to its original rank catches it.
        for event in doc["events"]:
            if event["phase"] == "decode":
                event["rank"] = 1 - event["rank"]
        with self.assertRaisesRegex(ValueError, "phase"):
            self.attribute(profile, doc)

    def test_independent_rank_origins_cannot_be_joined_without_a_common_anchor(self):
        profile, doc = self.paired(ranks=2, shift=10000)
        with self.assertRaisesRegex(ValueError, "phase"):
            self.attribute(profile, doc)


if __name__ == "__main__":
    unittest.main()
