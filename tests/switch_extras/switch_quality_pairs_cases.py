"""Synthetic, anonymous paired scores. No corpus, model, or device access."""

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_quality_pairs as quality
finally:
    sys.path.pop(0)


def _case(*names):
    samples = [
        {"id": sha256(str(i).encode()).hexdigest(), "category": name}
        for i, name in enumerate(names)
    ]
    gate = {"accuracy_bp": 0, "truncation_bp": 0}
    gates = {"overall": gate, "categories": {name: gate.copy() for name in names}}
    return samples, gates


def _arm(samples, counts, field="correct"):
    return [
        [
            {"id": sample["id"], "correct": False, "truncated": False, field: i < count}
            for i, sample in enumerate(samples)
        ]
        for count in counts
    ]


class QualityPairs(unittest.TestCase):
    def test_equal_totals_hide_regression_in_one_category(self):
        samples, gates = _case("a", "a", "b", "b")
        baseline = _arm(samples, [2] * 3)
        candidate = deepcopy(baseline)
        for rows in candidate:
            for row in rows:
                row["correct"] = not row["correct"]
        report = quality.compare(samples, baseline, candidate, gates)
        self.assertEqual(report["verdict"], "regression")
        self.assertEqual(report["reasons"], ["categories.a.accuracy.regression"])
        overall = report["overall"]
        self.assertEqual(overall["accuracy"]["verdict"], "within_limits")
        self.assertEqual(overall["accuracy"]["wins"], 6)
        self.assertEqual(overall["accuracy"]["losses"], 6)
        self.assertEqual(overall["accuracy"]["unchanged"], 0)
        self.assertEqual(report["categories"]["a"]["accuracy"]["losses"], 6)
        self.assertEqual(report["categories"]["b"]["accuracy"]["wins"], 6)
        for i, row in enumerate(overall["rounds"], 1):
            self.assertEqual(row["round"], i)
            self.assertEqual(row["accuracy"]["wins"], 2)
            self.assertEqual(row["accuracy"]["losses"], 2)

    def test_noise_and_strict_thresholds(self):
        samples, gates = _case("c", "c")
        baseline = _arm(samples, [2, 1, 2])
        gates["overall"]["accuracy_bp"] = 3333
        gates["categories"]["c"]["accuracy_bp"] = 3334
        report = quality.compare(samples, baseline, _arm(samples, [1] * 3), gates)
        self.assertEqual(report["reasons"], ["overall.accuracy.inconclusive"])
        row = report["overall"]["accuracy"]
        self.assertEqual(row["delta_bp"], {"numerator": -10000, "denominator": 3})
        self.assertEqual(row["baseline"]["sample_sd_bp"], {"lower": 2886, "upper": 2887})
        self.assertEqual(row["baseline"]["range_bp"], {"numerator": 5000, "denominator": 1})
        self.assertEqual(row["candidate"]["sample_sd_bp"], {"lower": 0, "upper": 0})
        candidate = _arm(samples, [1, 0, 1])
        equal_range = quality.compare(samples, baseline, candidate, gates)
        self.assertEqual(equal_range["verdict"], "inconclusive")
        for gate in (gates["overall"], gates["categories"]["c"]):
            gate["accuracy_bp"] = 5000
        equal_gate = quality.compare(samples, baseline, candidate, gates)
        self.assertEqual(equal_gate["verdict"], "within_limits")
        self.assertEqual(equal_gate["reasons"], [])
        self.assertFalse(equal_gate["quality_evidence"])
        self.assertFalse(equal_gate["deployment_permitted"])

    def test_truncation_direction_and_regression_precedence(self):
        samples, gates = _case("c", "c")
        baseline = _arm(samples, [2, 1, 2])
        candidate = _arm(samples, [1, 1, 1])
        for rows in candidate:
            rows[0]["truncated"] = True
        report = quality.compare(samples, baseline, candidate, gates)
        self.assertEqual(report["verdict"], "regression")
        self.assertIn("overall.accuracy.inconclusive", report["reasons"])
        self.assertIn("overall.truncation.regression", report["reasons"])
        self.assertEqual(report["overall"]["truncation"]["losses"], 3)
        self.assertEqual(report["overall"]["truncation"]["unchanged"], 3)
        reverse = quality.compare(samples, candidate, baseline, gates)
        self.assertEqual(reverse["overall"]["truncation"]["wins"], 3)
        self.assertEqual(reverse["verdict"], "within_limits")

    def test_check_all_two_sample_run_count_combinations(self):
        samples, gates = _case("c", "c")
        gates["overall"].update(accuracy_bp=1667, truncation_bp=1667)
        for values in product(range(3), repeat=6):
            left, right = values[:3], values[3:]
            b, c = [Fraction(x, 2) for x in left], [Fraction(x, 2) for x in right]
            for field, metric, sign in (
                ("correct", "accuracy", -1),
                ("truncated", "truncation", 1),
            ):
                adverse = sign * (sum(c) - sum(b)) / 3
                expected = "within_limits"
                if adverse > Fraction(1667, 10000):
                    expected = "regression" if adverse > max(b) - min(b) else "inconclusive"
                report = quality.compare(
                    samples, _arm(samples, left, field), _arm(samples, right, field), gates
                )
                self.assertEqual(report["overall"][metric]["verdict"], expected, (field, values))

    def test_order_and_score_integrity_on_both_arms(self):
        samples, gates = _case("a", "b")
        good = _arm(samples, [1] * 3)
        for edit in (
            lambda x: x.pop(),
            lambda x: x.append(x[-1]),
            lambda x: x[1].pop(),
            lambda x: x[2].reverse(),
            lambda x: x[2][1].update(id=samples[0]["id"]),
            lambda x: x[0][0].update(correct=1),
            lambda x: x[2][0].update(truncated=None),
            lambda x: x[1][1].update(extra=True),
        ):
            bad = deepcopy(good)
            edit(bad)
            for arms in ((good, bad), (bad, good)):
                with self.assertRaises(ValueError) as error:
                    quality.compare(samples, *arms, gates)
                self.assertNotIn(samples[0]["id"], str(error.exception))

    def test_manifest_and_gate_validation(self):
        samples, gates = _case("a", "b")
        for edit in (
            lambda s, g: s.clear(),
            lambda s, g: s.append(s[0]),
            lambda s, g: s[0].update(id="0" * 64),
            lambda s, g: s[1].update(id="x" * 64),
            lambda s, g: s[0].update(category=" "),
            lambda s, g: g["categories"].pop("a"),
            lambda s, g: g["categories"].update(c=g["overall"]),
            lambda s, g: g["overall"].update(accuracy_bp=True),
            lambda s, g: g["overall"].update(truncation_bp=1.0),
            lambda s, g: g["categories"]["b"].update(accuracy_bp=10001),
            lambda s, g: g["categories"]["a"].update(truncation_bp=-1),
            lambda s, g: g["overall"].pop("truncation_bp"),
        ):
            s, g = deepcopy((samples, gates))
            edit(s, g)
            with self.assertRaises(ValueError):
                quality.validate(s, g)

    def test_deterministic_private_and_detached(self):
        samples, gates = _case("c", "a")
        arm = _arm(samples, [1, 2, 1])
        frozen = deepcopy((samples, arm, gates))
        self.assertIsNone(quality.validate(samples, gates))
        report = quality.compare(samples, arm, arm, gates)
        self.assertEqual(report, quality.compare(samples, arm, arm, gates))
        text = json.dumps(report, allow_nan=False)
        self.assertNotIn(samples[0]["id"], text)
        self.assertNotIn(samples[1]["id"], text)
        report["overall"]["accuracy"]["tolerance_bp"] = 9999
        self.assertEqual((samples, arm, gates), frozen)


if __name__ == "__main__":
    unittest.main()
