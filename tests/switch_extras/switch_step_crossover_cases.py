"""Separate changes at the original peak from moving stalls in paired CPU steps."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_gdn_controls import ARMS, SQUARE
    from switch_step_crossover import peak_profile


def steps(*values):
    return {f"step{i + 1}": x for i, x in enumerate((*values, *([1] * (8 - len(values)))))}


def panel(native, patched, placebo=None):
    clocks = dict(native=native, repeat=steps(999), patched=patched, placebo=placebo or patched)
    return [
        dict(
            worker=w, block=b, order=[ARMS[k] for k in SQUARE[(w + b) % 4]], times=deepcopy(clocks)
        )
        for w in range(2)
        for b in range(8)
    ]


class StepCrossover(unittest.TestCase):
    def test_mean_of_peaks_reverses_the_sign_of_peak_of_means(self):
        rows = panel(steps(100, 55, 60), steps(80, 120, 60), steps(80, 60, 120))
        times = rows[0]["times"]
        wrongly_pooled = max(
            (times["patched"][k] + times["placebo"][k]) / 2 for k in times["native"]
        )
        self.assertEqual(wrongly_pooled - 100, -10)
        before = deepcopy(rows)
        report = peak_profile(rows, ("patched", "placebo"))
        self.assertEqual(rows, before)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertEqual(report["blocks"], 16)
        self.assertEqual(report["mean_delta_ns"], 20)
        self.assertEqual(report["mean_at_native_peak_ns"], -20)
        self.assertEqual(report["mean_relocation_ns"], 40)
        self.assertEqual(report["relocation_rate"], 1)
        self.assertEqual(report["native_peak_counts"]["step1"], 16)
        self.assertEqual(report["candidate_peak_counts"]["step2"], 8)
        self.assertEqual(report["candidate_peak_counts"]["step3"], 8)

    def test_shared_peak_and_native_tie_choose_highest_then_first(self):
        rows = panel(steps(100, 100, 100, 20), steps(90, 110, 110, 110), steps(65, 70, 95, 120))
        report = peak_profile(rows, ("patched",))
        self.assertEqual(report["mean_at_native_peak_ns"], 10)
        self.assertEqual(report["anchor_counts"]["step2"], 16)
        self.assertEqual(report["mean_relocation_ns"], 0)
        self.assertEqual(report["relocation_rate"], 0)
        for key in ("native_peak_counts", "candidate_peak_counts"):
            self.assertAlmostEqual(sum(report[key].values()), 16)
            self.assertAlmostEqual(report[key]["step3"], 16 / 3)
        split = peak_profile(rows, ("placebo",))
        self.assertEqual(split["anchor_counts"]["step3"], 16)
        self.assertEqual(split["mean_at_native_peak_ns"], -5)
        self.assertEqual(split["mean_relocation_ns"], 25)
        self.assertEqual(split["mean_delta_ns"], 20)
        self.assertEqual(split["relocation_rate"], 1)

    def test_one_out_of_32_repeats_relocates_by_one_ns(self):
        large = 2**62
        rows = panel(steps(large), steps(large))
        # Keep each eight-step sum inside the signed clock domain.
        rows[-1]["times"]["native"] = steps(large - 10)
        rows[-1]["times"]["patched"] = steps(large - 10)
        rows[-1]["times"]["placebo"] = steps(large - 10, 1, 1, 1, 1, 1, 1, large - 9)
        report = peak_profile(list(reversed(rows)), ("patched", "placebo"))
        self.assertEqual(report["mean_delta_ns"], 1 / 32)
        self.assertEqual(report["mean_at_native_peak_ns"], 0)
        self.assertEqual(report["mean_relocation_ns"], 1 / 32)
        self.assertEqual(report["relocation_rate"], 1 / 32)
        self.assertEqual(report["candidate_peak_counts"]["step8"], 0.5)

    def test_faster_peak_can_still_move(self):
        rows = panel(steps(100, 99), steps(60, 70))
        report = peak_profile(rows, ("patched",))
        self.assertEqual(report["mean_delta_ns"], -30)
        self.assertEqual(report["mean_at_native_peak_ns"], -40)
        self.assertEqual(report["mean_relocation_ns"], 10)
        self.assertEqual(report["relocation_rate"], 1)

    def test_reject_reused_blocks_invalid_arms_or_broken_square(self):
        rows = panel(steps(100), steps(50))
        for mutate in (
            lambda r: r.pop(),
            lambda r: r.__setitem__(1, r[0]),
            lambda r: r[0].update(worker=False),
            lambda r: r[0].update(block=8),
            lambda r: r[0]["order"].reverse(),
            lambda r: r[0]["times"].pop("repeat"),
            lambda r: r[0]["times"]["placebo"].pop("step2"),
            lambda r: r[0]["times"]["native"].update(step9=9),
        ):
            changed = deepcopy(rows)
            mutate(changed)
            with self.assertRaises(ValueError):
                peak_profile(changed, ("patched",))
        for arms in ((), ("native",), ("repeat",), ("patched", "patched"), ("patched", "repeat")):
            with self.assertRaises(ValueError):
                peak_profile(rows, arms)

    def test_clock_boundary_even_for_unselected_arm(self):
        rows = panel(steps(100), steps(50))
        times = rows[-1]["times"]
        times["repeat"] = steps(2**63 - 8)
        self.assertEqual(peak_profile(rows, ("patched",))["mean_delta_ns"], -50)
        for value in (0, -1, True, 1.0, 2**63 - 7, 2**63):
            times["repeat"] = steps(value)
            with self.assertRaises(ValueError):
                peak_profile(rows, ("patched",))


if __name__ == "__main__":
    unittest.main()
