"""Synthetic checks of paired decision gaps. No measured model results."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    from switch_adaptive_gp import search
    from switch_decision_audit import summary
finally:
    sys.path.pop(0)


def _screen(rows):
    ranking = sorted(rows, key=lambda item: (item["two"], item["one"]), reverse=True)
    return dict(
        action="screen",
        method="two",
        request=dict(candidate=ranking[0]["candidate"]),
        ranking=ranking,
    )


def _search(x, y, q, **options):
    return _screen(
        dict(candidate="abc"[row["index"]], one=row["one"], two=row["two"])
        for row in search(x, y, q, **options)
    )


def _scores(*values):
    # Dyadic probabilities make equality at the diagnostic threshold exact.
    return _screen(
        dict(candidate=name, one=v / 128 if len(values) == 1 else 0.75 * v / 128, two=v / 128)
        for name, v in zip("abc", values)
    )


class DecisionStability(unittest.TestCase):
    def test_correlated_three_task_reseed_reverses_first_choice(self):
        x = [[-1.0], [0.2], [1.0]]
        q = [[-0.5], [0.55], [1.2]]
        # Applying the SWITCH_CONTINUATION.md oracle to these inputs gives
        # (a - c) * 1e6 of (-9.19, -8.80) and (+13.71, +15.34), respectively.
        # Both datasets flip on reseeding. Different runs agree with the oracle.
        for value, reference_choice in ((0.0051, "c"), (0.0052, "a")):
            with self.subTest(value=value):
                y = [[0.08, -0.05, value], [0.0, 0.06, 0.02], [0.01, -0.02, 0.08]]
                base = _search(x, y, q, seed=7, draws=128)
                reseed = _search(x, y, q, seed=31, draws=128)
                refined = _search(x, y, q, seed=53, draws=256, refinement=True)
                for run, winner in ((base, "c"), (reseed, "a"), (refined, reference_choice)):
                    self.assertEqual(run["request"]["candidate"], winner)
                    first, second, third = run["ranking"]
                    self.assertEqual(third["candidate"], "b")
                    gap = first["two"] - second["two"]
                    self.assertGreater(gap, 1e-6)
                    self.assertLess(gap, 5e-5)
                self.assertEqual(summary(base, reseed, refined)["status"], "action_changed")

    def test_reversible_fixed_pair_ties_despite_different_single_scores(self):
        x = [[-1.0], [1.0]]
        y = [[0.1, -0.03, 0.06], [-0.07, -0.12, 0.02]]
        q = [[-0.9], [0.8]]
        runs = [
            _search(x, y, q, **kw)
            for kw in (dict(seed=7), dict(seed=31), dict(seed=53, draws=256, refinement=True))
        ]
        for run in runs:
            first, second = run["ranking"]
            self.assertEqual(first["two"], second["two"])
            self.assertGreater(first["one"], second["one"])
        self.assertEqual(summary(*runs)["status"], "primary_tie")

    def test_distant_third_candidate_noise_does_not_decide_a_close_race(self):
        # The leading gap stays at 8. The third candidate's gap varies by
        # 20, which is much smaller than its own minimum of 44.
        result = summary(_scores(88, 80, 44), _scores(96, 88, 32), _scores(84, 76, 30))
        self.assertEqual(result["status"], "stable")

    def test_competitors_match_by_identity_even_if_lower_ranks_swap(self):
        result = summary(_scores(88, 66, 63), _scores(88, 62, 64), _scores(88, 65, 62))
        self.assertEqual(result["status"], "stable")
        # Sorted gaps never move, but each named rival moves from 8 to 20.
        result = summary(_scores(88, 80, 68), _scores(88, 68, 80), _scores(88, 80, 68))
        self.assertEqual(result["status"], "near_tie")

    def test_third_place_can_threaten_an_otherwise_stable_first_choice(self):
        # b always trails by 8, but the gap to c moves from 14 to 30.
        result = summary(_scores(88, 80, 74), _scores(88, 80, 58), _scores(88, 80, 69))
        self.assertEqual(result["status"], "near_tie")

    def test_gap_equal_to_range_is_near_tie_and_zero_gap_takes_priority(self):
        base = _scores(88, 80, 40)
        other = _scores(88, 72, 40)
        self.assertEqual(summary(base, other, base)["status"], "near_tie")
        self.assertEqual(summary(base, other, _scores(88, 88, 40))["status"], "primary_tie")

    def test_first_choice_change_precedes_pool_and_tie_diagnostics(self):
        base = _scores(88, 80)
        tied = _scores(88, 88, 40)
        self.assertEqual(summary(base, tied, _scores(88, 90, 40))["status"], "action_changed")
        self.assertEqual(summary(base, tied, base)["status"], "pool_changed")
        self.assertEqual(summary(*[_scores(88) for _ in range(3)])["status"], "no_alternative")


if __name__ == "__main__":
    unittest.main()
