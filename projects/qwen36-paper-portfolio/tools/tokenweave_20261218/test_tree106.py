"""Synthetic, CPU-only checks for the S106 tree comparison."""
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import first57 as f
import tree106 as t
import tree_path23 as trees


CLASSES = list(range(12))


def anchor(row=0, reduced="same", *, split=False, local=0, length=7200):
    return dict(inputs=["private-input"]*4, local_sums=["private-local"]*4, reduced=reduced,
                loc=dict(row=row, total=7200, split=split, local=local if split else row,
                         length=length))


def arm():
    return NS(first={k: dict(prompt="private-"+k) for k in f.KEYS},
              rows={k: dict(request="private-"+k, cached=0, ids=[99991469]*512) for k in f.KEYS},
              proj={(k, pos): anchor() for k in f.MEASURED for pos in f.ANCHORS})


class Analysis(unittest.TestCase):
    def test_same_zone_class_can_span_distinct_zones(self):
        x, y = anchor(), anchor(600)
        self.assertEqual(t.witness(trees, CLASSES, x, y), "other_tree_same_output")
        self.assertEqual(t.witness(trees, [0]*12, x, y), "same_tree_same_output")
        y["reduced"] = "different"
        self.assertEqual(t.witness(trees, CLASSES, x, y), "other_tree_other_output")
        self.assertEqual(t.witness(trees, [0]*12, x, y), "same_tree_other_output")
        y["inputs"][-1] = "changed"
        self.assertEqual(t.witness(trees, CLASSES, x, y), "prior_difference")

    def test_coincident_free_native_and_independent_coverage(self):
        control, native, b = arm(), arm(), arm()
        key = "request-14"
        control.proj[key, 0] = anchor(600, "private-other")
        b.proj[key, 0] = anchor(600, "private-other", split=True, local=300, length=3600)
        # A local output changed first here. Never classify it as a reduction-only discrepancy.
        b.proj[key, 7167]["local_sums"][0] = "private-change"
        b.rows[key]["ids"][0] += 1
        out = t.compare(trees, CLASSES, control, native, b)
        self.assertEqual(out["native38_B71"]["all"]["first_difference_local_projection"], 1)
        self.assertEqual(out["native38_B71"]["at_zero"]["other_tree_other_output"], 1)
        self.assertEqual(out["native38_B71"]["first_output_flips"], [key])
        self.assertEqual(out["native27_B71"]["at_zero"]["same_tree_same_output"], 32)
        evidence = out["B71_free_native_witness"]["at_zero"]
        self.assertEqual(evidence["of_those_native27_same_tree_same_output"], 1)
        self.assertEqual(evidence["either_free_native_same_input_local_tree_output"], 32)
        self.assertEqual(out["B71_split_vs_unsplit_logical_width"], dict(preserved=1, changed=0))
        self.assertEqual(out["contradiction_count"], 0)
        for flag in ("formal", "performance_credit", "numerical_gate_passed", "causal_attribution"):
            self.assertFalse(out[flag])
        for token in ("private-", "99991469", "sha256", "local_sums"):
            self.assertNotIn(token, json.dumps(out))

    def test_changed_signature_and_unexplained_same_tree_are_separate(self):
        c, n, b = arm(), arm(), arm()
        b.proj["request-02", 0] = anchor(600, "other", split=True, local=0, length=3600)
        out = t.compare(trees, CLASSES, c, n, b)
        self.assertEqual(out["contradiction_count"], 3)
        self.assertEqual(out["native38_B71"]["at_zero"]["same_tree_other_output"], 1)
        self.assertEqual(out["B71_split_vs_unsplit_logical_width"]["changed"], 1)

    def test_mismatch_and_incomplete_grid_refused(self):
        c, n, b = arm(), arm(), arm()
        b.rows["request-04"]["cached"] += 1
        with self.assertRaisesRegex(f.Invalid, "APC"):
            t.compare(trees, CLASSES, c, n, b)
        b.rows["request-04"]["cached"] = 0
        del b.proj["request-04", 0]
        with self.assertRaisesRegex(ValueError, "anchor missing"):
            t.compare(trees, CLASSES, c, n, b)
        with self.assertRaisesRegex(f.Invalid, "coverage"):
            t.panel({"rows": 1})

    def test_pinned_report_first_and_errors_redacted(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/t.S103
            path.mkdir()
            (path/"report.json").write_text("private-content", encoding="utf-8")
            with patch.object(f, "readers", side_effect=AssertionError("must not import")):
                with self.assertRaisesRegex(f.Invalid, "report.json"):
                    t.load(Path(folder))
                with patch.object(sys, "argv", ["tree106.py", folder]), \
                        patch.object(sys, "stdout", new_callable=StringIO) as stream:
                    self.assertEqual(t.main(), 3)
                self.assertEqual(json.loads(stream.getvalue())["status"], "incomplete_evidence")
                self.assertNotIn("private", stream.getvalue())
                self.assertNotIn(folder, stream.getvalue())


if __name__ == "__main__":
    unittest.main()
