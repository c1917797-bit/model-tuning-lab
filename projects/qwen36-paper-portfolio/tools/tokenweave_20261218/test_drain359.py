"""Synthetic drain intervals. Do not treat capacity as an observed arrival time."""
import unittest

from drain359 import counts, packets, trace333
from test_audit334 import fixture


def replay(puts=(4, 8, 15), gets=(5, 14, 17), first_take=1, second_take=2,
           second_n=2, sizes=(350, 240, 260), gap=0):
    clocks = [(1, 7), (10, 20), (22, 30)]
    events = list(zip(puts, gets, strict=True))
    groups = events[:first_take], events[first_take:first_take+second_take], events[first_take+second_take:]
    trace = [dict(pid=4, step=42+j, begin=b, end=e, arrivals=rows)
             for j, ((b,e),rows) in enumerate(zip(clocks, groups, strict=True))]
    steps = [(1,sizes[0],0,0), (second_n,sum(sizes[1:second_n+1]),1,2)]
    frame = dict(first=123, steps=steps, prefill=steps, gap=gap)
    return packets(trace,[frame],[sizes])[0]


class DrainTest(unittest.TestCase):
    def test_consumed_after_first_pop(self):
        r = replay()
        self.assertEqual((r["queue_at_entry"],r["second_taken"],r["second_scheduled"]), (1,2,2))
        self.assertEqual((r["taken_after_entry"],r["taken_after_first_pop"]), (1,1))
        self.assertTrue(r["requires_new_add_at_entry"])
        self.assertTrue(r["requires_new_add_at_first_pop"])
        self.assertEqual(counts([dict(r, native_second=1)])["entry_changes_vs_native"], 1)
        self.assertEqual(counts([dict(r, native_second=1)])["predicted_from_entry"], 0)

    def test_arrival_before_first_pop(self):
        r = replay(puts=(4,8,12))
        self.assertTrue(r["requires_new_add_at_entry"])
        self.assertFalse(r["requires_new_add_at_first_pop"])
        self.assertEqual(r["taken_after_first_pop"], 0)

    def test_first_drain_backlog(self):
        r = replay(puts=(4,5,8),gets=(5,6,13),first_take=2,second_take=1)
        self.assertEqual((r["second_backlog"],r["queue_at_entry"]), (1,1))
        self.assertEqual(counts([r])["predicted_from_entry"], 1)
        self.assertFalse(r["requires_new_add_at_entry"])

    def test_consumed_excess_not_scheduled(self):
        r = replay(second_n=1)
        self.assertEqual(r["taken_after_first_pop"], 1)
        self.assertFalse(r["requires_new_add_at_entry"])
        self.assertFalse(r["requires_new_add_at_first_pop"])

    def test_untaken_before_and_after_return(self):
        for last in (19,21):
            r = replay(puts=(4,8,last),gets=(5,14,24),second_take=1,second_n=1)
            self.assertEqual((r["unconsumed_at_exit"],r["enqueued_after_exit"]),
                             (int(last <= 20),int(last > 20)))
            self.assertFalse(r["requires_new_add_at_entry"])

    def test_unknown_capacity_and_invalid_frontiers(self):
        r = replay(gap=896)
        self.assertIsNone(r["requires_new_add_at_entry"])
        self.assertIsNone(r["requires_new_add_at_first_pop"])
        self.assertEqual(counts([r])["unknown"], 1)
        with self.assertRaises(ValueError):
            replay(puts=(4,8,21),gets=(5,14,24),second_take=1,second_n=2)
        with self.assertRaises(ValueError):
            replay(puts=(4,8,19))

    def test_s333_conversion_and_mismatch(self):
        _, recv, pop, steps, _ = fixture()
        rows = trace333(recv,pop,steps)
        self.assertEqual(rows[1]["begin"],steps[1][4])
        self.assertEqual(rows[1]["arrivals"][0],(recv[1][7],pop[1][3]))
        self.assertEqual(len(rows[1]["arrivals"]),31)
        with self.assertRaises(ValueError):
            trace333(recv, list(reversed(pop)), steps)
        with self.assertRaises(ValueError):
            trace333(recv, pop, steps[:-1])


if __name__=="__main__":
    unittest.main()
