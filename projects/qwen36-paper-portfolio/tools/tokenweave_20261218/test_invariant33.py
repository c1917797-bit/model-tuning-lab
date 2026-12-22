import unittest
import invariant33 as inv


class Verdict(unittest.TestCase):
    def setUp(self):
        self.initial = {k: {"count":0} for k in ("native_live","native_candidate","candidate_live","native_repeat")}
        self.series = [dict(layout=l, changed_vs_live=0, unique=1, different_calls=0) for l in inv.prior.LAYOUTS]
        self.swap = {k: {"count":0} for k in ("native_to_candidate","candidate_to_live","native_to_live")}

    def judge(self):
        return inv.verdict(self.initial, self.series, self.swap)

    def test_strict(self):
        self.assertEqual(self.judge(), "probe_only_pass")
        self.initial["native_repeat"]["count"] = 1
        self.assertEqual(self.judge(), "first_pass_rejected")

    def test_repeat(self):
        self.series[1]["changed_vs_live"] = 1
        self.assertEqual(self.judge(), "repeat_rejected")
        self.series.pop()
        self.assertEqual(self.judge(), "incomplete")

    def test_swap(self):
        self.swap["candidate_to_live"]["count"] = 1
        self.assertEqual(self.judge(), "swap_rejected")
        self.swap.clear()
        self.assertEqual(self.judge(), "incomplete")

    def test_involutive(self):
        ids = list(range(13))
        ids[7],ids[9] = ids[9],ids[7]
        order, lengths = inv.base.schedule(ids)
        self.assertEqual(lengths, inv.base.KW["actual_seq_lengths"])
        self.assertEqual([inv.base.LENGTHS[i] for i in ids], inv.base.LENGTHS)
        self.assertEqual([order[i] for i in order], list(range(25)))
