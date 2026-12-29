"""Synthetic msprof clock checks. No device, service or timing measurement."""

from fractions import Fraction
from math import ceil, floor
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from switch_profile import ms
    from switch_rewrite_clock import align, audit, audit_groups


def clocks(*points, ppm=0, error=0):
    return {
        "schema": "switch-rewrite-clock/v1",
        "max_drift_ppm": ppm,
        "event_error_ns": error,
        "anchors": [
            dict(device_ns=x, host_ns=y, error_ns=e)
            for x, y, e in (points or [(0, 0, 0), (400, 400, 0)])
        ],
    }


def step(a, b):
    return dict(start_ns=a, end_ns=b, slots=[[0, 1, 0, 1]])


def event(a, b):
    return a, b, "compute", "matmul"


class ClockCases(unittest.TestCase):
    def test_activation_single_pass_complete_and_exclusive(self):
        groups = [
            ([step(100, 110), step(110, 150)], (99, 150)),
            ([], (150, 200)),
            ([step(210, 220)], (201, 230)),
        ]
        events = [event(210, 220), event(100, 110), event(113, 120), event(210, 220)]
        results = audit_groups(groups, events, clocks())
        self.assertEqual([r["indices"] for r in results], [[[1], [2]], [], [[0, 3]]])
        self.assertEqual(results, [audit(steps, events, clocks(), window=w) for steps, w in groups])
        for a, b in [(1, 90), (200, 201), (150, 151), (149, 211), (240, 260), (420, 500)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                audit_groups(groups, events + [event(a, b)], clocks())
        for bad in [
            [],
            [groups[0]] * 2,
            groups[::-1],
            [([], (0, 102)), groups[0]],
            [([step(100, 110)], None)],
            [(None,)],
        ]:
            with self.subTest(groups=bad), self.assertRaises(ValueError):
                audit_groups(bad, [], clocks())

    def test_touching_group_boundaries(self):
        groups = [([step(100, 200)], (100, 200)), ([step(200, 300)], (200, 300))]
        events = [event(100, 200), event(200, 300)]
        got = audit_groups(groups, events, clocks())
        self.assertEqual([r["indices"] for r in got], [[[0]], [[1]]])
        with self.assertRaises(ValueError):
            audit_groups(groups, [event(170, 200)], clocks(ppm=1))

    def test_parser_overlapping_streams_large_epoch_and_offset(self):
        csv = ROOT / "examples/switch_profile/compute/kernel_details.csv"
        ranks, ignored = ms.read_tasks([csv])
        self.assertFalse(ignored)
        t = 2**59 + 13
        clock = clocks((0, t, 0), (200000, t + 200000, 0))
        del clock["event_error_ns"]
        steps = [step(t, t + 100000), step(t + 100000, t + 200000)]
        for raw in ranks.values():
            trial = audit(steps, raw, clock)
            self.assertEqual(trial["outside"], 0)
            self.assertEqual(trial["max_endpoint_error_ns"], 0)
            self.assertEqual(trial["indices"], [list(range(4)), list(range(4, 8))])
            self.assertEqual(sum(trial["events"], []), [(a + t, b + t, f, n) for a, b, f, n in raw])

    def test_original_indices_preserve_order_and_duplicates(self):
        active = event(140, 180)
        events = [event(300, 450), active, event(0, 100), event(100, 101), active]
        result = audit([step(100, 200), step(200, 300)], events, clocks())
        self.assertEqual(result["events"], [[active, events[3], active], []])
        self.assertEqual(result["indices"], [[1, 3, 4], []])
        self.assertEqual(result["outside"], 2)

    def test_no_clipping_and_no_unattributed_activity(self):
        steps = [step(100, 200), step(201, 300)]
        for a, b in [(190, 210), (200, 201), (90, 95), (300, 310), (99, 101), (299, 320)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                align(steps, [event(a, b)], clocks(), window=(90, 310))
        with self.assertRaises(ValueError):
            align([step(100, 200), step(200, 300)], [event(190, 210)], clocks())

    def test_idle_replica_must_inspect_group(self):
        with self.assertRaises(ValueError):
            align([], [], clocks())
        with self.assertRaises(ValueError):
            align([], [event(100, 101)], clocks(), window=(100, 200))
        outside = [event(1, 100), event(200, 201)]
        self.assertEqual(align([], outside, clocks(), window=(100, 200)), [])
        self.assertEqual(align([], [], clocks(), window=(100, 200)), [])

    def test_drift_can_change_direction(self):
        # Both adjacent intervals saturate the drift envelope in opposite directions.
        clock = clocks((0, 0, 0), (1000, 1001, 0), (2000, 2000, 0), ppm=1000)
        result = audit(
            [step(0, 1001), step(1001, 2000)],
            [event(0, 1000), event(1000, 2000), event(499, 500)],
            clock,
        )
        self.assertEqual(result["events"], [[event(0, 1001), event(499, 501)], [event(1001, 2000)]])
        self.assertEqual(result["max_endpoint_error_ns"], 1)

    def test_rounding_cannot_decide_membership(self):
        # At x=100, the anchor pair allows 99.9999..100.0001 host ns.
        for a, b in [(100, 101), (99, 100), (199, 200), (200, 201)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                align([step(100, 200)], [event(a, b)], clocks(ppm=1))
        result = audit([step(100, 200)], [event(101, 199)], clocks(ppm=1))
        self.assertEqual(result["max_endpoint_error_ns"], 1)

    def test_anchor_and_event_error_are_both_counted(self):
        clock = clocks((0, 100, 1), (2000, 2100, 1), ppm=1000, error=1)
        result = audit([step(997, 1203)], [event(900, 1100)], clock)
        self.assertEqual(result["events"], [[event(1000, 1200)]])
        self.assertEqual(result["max_endpoint_error_ns"], 3)
        with self.assertRaises(ValueError):
            align([step(998, 1203)], [event(900, 1100)], clock)
        with self.assertRaises(ValueError):
            align([step(100, 200)], [event(90, 100)], clocks(error=1))

    def test_nonlocal_anchor_constraints(self):
        wide = clocks((0, 100, 0), (50, 151, 5), (100, 199, 6), (200, 300, 0))
        trial = audit([step(150, 200)], [event(50, 100)], wide)
        self.assertEqual(trial["events"], [[event(150, 200)]])
        self.assertEqual(trial["max_endpoint_error_ns"], 0)
        impossible = clocks((0, 100, 0), (100, 205, 5), (200, 310, 0))
        with self.assertRaises(ValueError):
            align([step(150, 200)], [], impossible)

    def test_fraction_reference_against_every_anchor(self):
        # Compare with direct max/min over every cone instead of the two-pass sweep.
        origin = 2**59 + 13
        points = [(origin + 1000 * i, 500 + 1000 * i + (i % 3) - 1, (i % 5) + 1) for i in range(23)]
        clock = clocks(*points, ppm=1283, error=2)
        rate = Fraction(1283, 10**6)

        def lower(x):
            return max(x + y - a - e - rate * abs(x - a) for a, y, e in points)

        def upper(x):
            return min(x + y - a + e + rate * abs(x - a) for a, y, e in points)

        def estimate(x):
            return floor((lower(x) + upper(x) + 1) / 2)

        raw = [event(origin + a, origin + a + 37) for a in range(100, 21800, 173)]
        got = audit([step(550, 22450)], raw, clock)
        want = [event(estimate(a), estimate(b)) for a, b, _, _ in raw]
        self.assertEqual(got["events"], [want])
        errors = [
            max(n - lower(x - 2), upper(x + 2) - n)
            for row, expected in zip(raw, want)
            for x, n in zip(row[:2], expected[:2])
        ]
        self.assertEqual(got["max_endpoint_error_ns"], ceil(max(errors)))

    def test_no_uncovered_or_extrapolated_windows(self):
        for window in [(98, 200), (100, 201), (99, 200)]:
            with self.subTest(window=window), self.assertRaises(ValueError):
                align([], [], clocks((10, 99, 1), (111, 200, 1)), window=window)
        clock = clocks((100, 50, 0), (300, 250, 0))
        raw = [event(0, 100), event(100, 300), event(300, 600)]
        self.assertEqual(align([step(50, 250)], raw, clock), [[event(50, 250)]])

    def test_unresolvable_durations(self):
        with self.assertRaises(ValueError):
            align([step(50, 60)], [event(1, 2)], clocks((0, 50, 0), (20, 60, 0), ppm=500000))
        with self.assertRaises(ValueError):
            align([step(100, 200)], [event(110, 112)], clocks(error=1))

    def test_invalid_steps_events_or_clocks(self):
        for bad in [
            None,
            clocks((100, 100, 0)),
            clocks((0, 0, 0), (0, 100, 0)),
            clocks((0, 300, 0), (200, 200, 0)),
            clocks((0, 0, 0), (400, 400, -1)),
            clocks((0, 0, 0), (2**63, 400, 0)),
            clocks(ppm=1_000_000),
            clocks(ppm=True),
            clocks(error=0.1),
            dict(clocks(), schema="unknown"),
            dict(clocks(), estimated=True),
        ]:
            with self.subTest(clock=bad), self.assertRaises(ValueError):
                align([step(100, 200)], [], bad)
        for steps in [[step(10, 20), step(19, 30)], [step(15, 15)], [step(False, 10)], [{}]]:
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                align(steps, [], clocks(), window=(0, 100))
        for window in [(150, 300), (0, 199), (200, 100), (True, 300), (0,)]:
            with self.subTest(window=window), self.assertRaises(ValueError):
                align([step(100, 200)], [], clocks(), window=window)
        for bad in [event(12, 12), event(True, 12), event(-1, 12), (0, 20), (1, 2, "", None)]:
            with self.subTest(event=bad), self.assertRaises(ValueError):
                align([step(100, 200)], [bad], clocks())
