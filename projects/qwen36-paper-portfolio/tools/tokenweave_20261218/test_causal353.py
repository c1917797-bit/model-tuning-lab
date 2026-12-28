import unittest

from causal353 import bound, candidates, exposure, full_reuse, timeline


def event(n=2, rows=7170, spec=1, active=True):
    return dict(requests=n, scheduled=rows, spec=spec, hits=[0] if active else [])


class TestCausal353(unittest.TestCase):
    def setUp(self):
        self.steps = [(1, 299, 0, 0), (1, 7168, 1, 2), (1, 301, 2, 4), (0, 0, 3, 5)]
        self.layout = full_reuse([299, 7168, 301], self.steps, 0)

    def test_packet_map_and_skipped_steps(self):
        packets = [self.steps, [(1, 302, 0, 0), (1, 299, 1, 1), (0, 0, 2, 3)], self.steps]
        one = [event(), event(3, 305, 2, False)]
        self.assertEqual(timeline(packets, one+one), ([[1], [], [1]], True))

    def test_non_unique_or_unbound_trace_never_exonerates(self):
        for events in ([event()], [event(3, 305, 2), event()],
                       [event(spec=2), event(3, 305, 2)]):
            self.assertEqual(timeline([self.steps], events), ([None], False))
        self.assertEqual(timeline([self.steps], [event(active=False)]), ([[]], False))
        self.assertEqual(exposure(self.steps, [], None, 1), "unknown_vtc")

    def test_first_changed_token_includes_its_own_step_only(self):
        self.assertEqual(bound(self.steps, self.layout, 1, 1, True), (1, "fifo_prefill"))
        self.assertEqual(bound(self.steps, self.layout, 0, 1, True), (0, "fifo_prefill"))
        self.assertEqual(exposure(self.steps, [1], [1], 0), "neither")
        self.assertEqual(exposure(self.steps, [1], [1], 1), "both")

    def test_after_prefill_upper_bound_counts_active_steps(self):
        self.assertEqual(bound(self.steps, self.layout, 0, 2, True), (1, "fifo_all_active"))
        self.assertEqual(bound(self.steps, self.layout, 0, 3, True), (2, "fifo_all_active"))
        self.assertEqual(bound(self.steps, self.layout, 1, 2, True), (2, "fifo_all_active"))
        short = list(self.steps)
        short[2] = (1, 301, 1, 2)
        self.assertEqual(bound(short, self.layout, 0, 3, True), (3, "packet"))

    def test_keep_unknown_layout_and_stop_conservative(self):
        self.assertEqual(bound(self.steps, None, 1, 1, True), (3, "packet"))
        self.assertEqual(bound(self.steps, self.layout, 1, 1, False), (3, "packet"))
        self.assertEqual(bound(self.steps, self.layout, 1, 50, True), (3, "packet"))
        with self.assertRaises(ValueError):
            exposure(self.steps, [], [], len(self.steps))

    def test_guard_is_only_a_ceiling_and_vtc_is_separate(self):
        steps = [(1, 7168, 0, 0), (1, 7166, 1, 2), (1, 7167, 1, 2),
                 (2, 8062, 1, 2), (1, 7165, 1, 1)]
        self.assertEqual(candidates(steps), [1, 3])
        self.assertEqual(exposure(steps, [], [2], 3), "vtc_hit")
        self.assertEqual(exposure(steps, [1], [3], 2), "projection_possible")
