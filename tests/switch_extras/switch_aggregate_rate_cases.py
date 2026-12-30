"""Direct sums over all, single and omitted pairs. Synthetic clocks, no service."""

from fractions import Fraction
from random import Random
import unittest

import switch_joint_cases as joint
import switch_target_noise_cases as noise

risk = joint.evidence.risk


class AggregateRate(unittest.TestCase):
    def test_exact_ratio_and_sensitivity_for_unequal_outputs(self):
        rng = Random(23178)
        for repeats in range(3, 11):
            for _ in range(12):
                arms = [
                    [(rng.randint(2, 1024), rng.randint(1, 10**9)) for _ in range(repeats)]
                    for _ in range(2)
                ]

                def ratio(indices):
                    (a, sa), (b, sb) = [
                        (sum(side[i][0] for i in indices), sum(side[i][1] for i in indices))
                        for side in arms
                    ]
                    return Fraction(b * sa, a * sb)

                full = set(range(repeats))
                row, result = risk.compare(*arms)
                self.assertEqual(result, ratio(full))
                self.assertEqual(row["ratios"], [float(ratio({i})) for i in range(repeats)])
                omitted = [ratio(full - {i}) for i in range(repeats)]
                self.assertEqual(row["leave_one_out"], list(map(float, omitted)))
                self.assertEqual(
                    row["sensitive_to_one_pair"], any((x >= 1) != (result >= 1) for x in omitted)
                )
                self.assertEqual(row["relative_pass"], result >= 1)

    def test_sub_nanosecond_ratio_rounding_keeps_the_sign_and_absolute_floor(self):
        n = 10**17
        a = [(1, n)] * 3
        b = a[:2] + [(1, n + 1)]
        row, _ = risk.compare(a, b)
        self.assertEqual(row["pooled_ratio"], 1)
        self.assertFalse(row["relative_pass"])
        self.assertLess(row["throughput_margin"], 0)
        self.assertTrue(row["sensitive_to_one_pair"])
        for bad in ([(True, 1)] * 3, [(1, 0)] * 3, a[:-1]):
            with self.assertRaises(ValueError):
                risk.compare(bad, b)
        equal_work = [dict(control=[1] * 3, treatment=[3, 3, 1])]
        cells = [dict(workload=dict(weight=1))]
        panel, gain = risk.joint(
            cells, dict(throughput_ratio=1.5), [dict(min_throughput_tps=2)], fixed=equal_work
        )
        self.assertEqual(gain, Fraction(4, 5))
        self.assertTrue(panel["relative_pass"])
        self.assertFalse(panel["absolute_pass"])
        self.assertAlmostEqual(panel["throughput_margin"], -0.1)

    def test_cost_cannot_be_cleared_by_the_medians_alone(self):
        for mixed in (False, True):
            f = joint.Decisions()
            f.setUp()
            self.addCleanup(f.doCleanups)
            # All outputs match. 3x200 ms vs 100+100+200 ms, median gain
            # 100%, pooled gain 50%. Strong priors cannot change the debit.
            rec = noise.example(f, mixed=mixed, control=(200,) * 3, treatment=(100, 100, 200))
            row = f.plan([rec])["observations"][0]
            self.assertTrue(row["screening_pass"])
            self.assertAlmostEqual(row["gain"], 1)
            self.assertAlmostEqual(row["pooled"]["gain"], 0.5)
            prior = dict(route="probe", posterior=2, sd=0.01, evidence=[dict(id="prior")])
            for price, route in ((0.49, "review_candidate"), (0.5, "review"), (0.51, "review")):
                fit = joint.rank.calibrate(row, prior, 0.1, price, receipt=rec)
                self.assertGreater(fit["net_lower"], 0)
                self.assertEqual(fit["route"], route)
                if price >= 0.5:
                    self.assertIn("pooled", fit["reason"])

    def test_overlap_uses_shared_wall_instead_of_adding_class_durations(self):
        f = joint.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        rec = noise.example(f, (True, False), mixed=True, treatment=(2000, 100, 80))
        # The second cohort sets the wall, the first is slower in total.
        for pair in rec["cells"][0]["pairs"]:
            for arm in pair:
                for r in arm["requests"][1]:
                    r.update(first_ms=1000, last_ms=2000, end_ms=4000)
        row = f.plan([rec])["observations"][0]
        self.assertFalse(row["screening_pass"])
        self.assertEqual(row["pooled"]["gain"], 0)
        self.assertTrue(row["pooled"]["wall"]["relative_pass"])
        self.assertFalse(row["pooled"]["cells"][0]["relative_pass"])
