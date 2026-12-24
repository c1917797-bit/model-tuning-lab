import unittest
from shapes188 import compare


def packet(n,decode=1):
    pre=[(n,100,0,0)]
    return dict(first=2923,request="request",prefill=pre,gap=0,steps=pre+[(0,0,1,1)]*decode)


class BlindSteps(unittest.TestCase):
    def test_prefill_before_choice(self):
        a,b=[packet(1)],[packet(2)]
        one,=compare([a,b],a)["exceptions"]
        self.assertEqual(one["prefill_matches"],[True,False])
        self.assertEqual(one["all_steps_match"],[True,False])

    def test_decode_can_change(self):
        a,b=[packet(1)],[packet(1,2)]
        one,=compare([a],b)["exceptions"]
        self.assertEqual(one["prefill_matches"],[True])
        self.assertEqual(one["all_steps_match"],[False])

    def test_identical_aggregate_does_not_identify_worker(self):
        a=[packet(1)]
        out=compare([a],a)
        self.assertFalse(out["observed_worker_order"])
        self.assertEqual(out["exceptions"],[])

    def test_binding(self):
        a=packet(1)
        for bad in ([],[dict(a,request="different")],[dict(a,first=2924)]):
            with self.assertRaises(ValueError):
                compare([[a]],bad)
