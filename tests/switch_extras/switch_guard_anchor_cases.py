"""Two synthetic timing panels. The first fixes locations before the second is seen."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
with patch.object(sys, "path", [str(HERE), str(HERE.parents[1] / "scripts"), *sys.path]):
    from switch_step_crossover_cases import panel, steps
    from switch_step_crossover import peak_profile
    from switch_guard_anchor import audit


class GuardAnchor(unittest.TestCase):
    def test_posthoc_selection_can_reverse_the_fixed_step_result(self):
        prior = panel(steps(150, 80, 40), steps(1, 2, 900))
        repeat = panel(steps(50, 120, 100), steps(80, 80, 145))
        original = deepcopy((prior, repeat))
        out = audit(prior, repeat, "native", ("patched",))
        self.assertEqual((prior, repeat), original)
        self.assertEqual(out, json.loads(json.dumps(out, allow_nan=False)))
        self.assertEqual(out["anchors"], ["step1"])
        self.assertEqual(out["mean_fixed_ns"], 30)
        self.assertEqual(out["posthoc_ns"], -40)
        self.assertEqual(out["candidate_gap_ns"], 65)
        self.assertEqual(out["reference_gap_ns"], 70)
        self.assertEqual(out["mean_delta_ns"], 25)
        self.assertEqual(out["relocation_rate"], 1)
        self.assertEqual(out["candidate_off_anchor_rate"], 1)
        self.assertEqual(out["reference_off_anchor_rate"], 1)
        for row in prior:
            row["times"]["patched"] = steps(10, 999999)
        self.assertEqual(audit(prior[::-1], repeat[::-1], "native", ("patched",)), out)
        for row in repeat:
            row["times"]["native"] = steps(10, 1, 9999)
        self.assertEqual(audit(prior, repeat, "native", ("patched",))["anchors"], ["step1"])

    def test_all_tied_first_panel_medians_and_shared_second_peak(self):
        prior = panel(steps(100, 100, 50), steps(1))
        prior[0]["times"]["native"]["step8"] = 100000
        repeat = panel(steps(140, 100, 140), steps(125, 180, 180))
        out = audit(prior, repeat, "native", ("patched",))
        self.assertEqual(out["anchors"], ["step1", "step2"])
        self.assertEqual(out["mean_fixed_ns"], 32.5)
        self.assertEqual(out["candidate_gap_ns"], 27.5)
        self.assertEqual(out["reference_gap_ns"], 20)
        self.assertEqual(out["posthoc_ns"], 40)
        self.assertEqual(out["mean_delta_ns"], 40)
        self.assertEqual(out["relocation_rate"], 0)
        self.assertEqual(out["candidate_off_anchor_rate"], 0)
        self.assertEqual(out["reference_off_anchor_rate"], 0)

    def test_half_ns_median_at_large_clock_and_one_changed_repeat(self):
        t = 2**56
        prior = panel(steps(t, t), steps(3))
        for row in prior[8:]:
            row["times"]["native"]["step2"] += 1
        repeat = panel(steps(t, t + 1), steps(t, t + 1))
        repeat[0]["times"]["placebo"] = steps(t + 2, t + 1)
        out = audit(prior, repeat, "native", ("patched", "placebo"))
        self.assertEqual(out["anchors"], ["step2"])
        self.assertEqual(out["blocks"], 16)
        self.assertEqual(out["mean_delta_ns"], 1 / 32)
        self.assertEqual(out["candidate_gap_ns"], 1 / 32)
        self.assertEqual(out["relocation_rate"], 1 / 32)
        self.assertEqual(out["reference_gap_ns"], 0)
        self.assertEqual(out["mean_fixed_ns"], 0)

    def test_independent_repeat_peaks_match_existing_crossover(self):
        prior = panel(steps(100, 90, 90), steps(1))
        repeat = panel(steps(100, 100, 60), steps(80, 120, 60), steps(80, 60, 120))
        for arms in (("patched",), ("placebo",), ("patched", "placebo")):
            out = audit(prior, repeat, "native", arms)
            paired = peak_profile(repeat, arms)
            self.assertEqual(out["mean_delta_ns"], paired["mean_delta_ns"])
            self.assertEqual(out["posthoc_ns"], paired["mean_at_native_peak_ns"])
            self.assertEqual(out["relocation_rate"], paired["relocation_rate"])
            self.assertEqual(out["mean_fixed_ns"], -20)
            self.assertEqual(out["candidate_gap_ns"], 40)
        self.assertEqual(out["posthoc_ns"], 0)
        self.assertEqual(out["relocation_rate"], 0.5)

    def test_repeat_and_patch_placebo_contrasts_use_their_own_reference(self):
        prior = panel(steps(200, 20), steps(100, 110))
        repeat = panel(steps(101, 90), steps(10, 110), steps(111, 106))
        for row in repeat:
            row["times"]["repeat"] = steps(98, 109)
        native = audit(prior, repeat, "native", ("repeat",))
        self.assertEqual(native["anchors"], ["step1"])
        self.assertEqual(native["mean_fixed_ns"], -3)
        self.assertEqual(native["mean_delta_ns"], 8)
        pair = audit(prior, repeat, "patched", ("placebo",))
        self.assertEqual(pair["anchors"], ["step2"])
        self.assertEqual(pair["mean_fixed_ns"], -4)
        self.assertEqual(pair["mean_delta_ns"], 1)
        self.assertEqual(pair["posthoc_ns"], -4)

    def test_invalid_prior_repeat_or_contrast_rejected(self):
        rows = panel(steps(100), steps(100))
        for reference, arms in (
            ("native", ()),
            ("native", ("patched", "patched")),
            ("native", ("repeat", "patched")),
            ("patched", ("repeat",)),
            ("placebo", ("patched",)),
            ("native", ["patched"]),
        ):
            with self.assertRaises(ValueError):
                audit(rows, rows, reference, arms)
        for mutate in (
            lambda r: r.pop(),
            lambda r: r.__setitem__(1, r[0]),
            lambda r: r[0]["order"].reverse(),
            lambda r: r[0]["times"]["repeat"].update(step8=True),
            lambda r: r[0]["times"]["native"].update(step1=2**63 - 7),
        ):
            bad = deepcopy(rows)
            mutate(bad)
            for pair in ((bad, rows), (rows, bad)):
                with self.assertRaises(ValueError):
                    audit(*pair, "native", ("patched",))


if __name__ == "__main__":
    unittest.main()
