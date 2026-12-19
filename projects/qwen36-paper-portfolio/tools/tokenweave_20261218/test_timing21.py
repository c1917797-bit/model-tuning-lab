import unittest

import timing21_audit as t


def sample(i):
    n = 7200 if i != 2 else 7199
    layers = list(range(i % 8, 63, 8)) if i != 2 else []
    ms = dict(gdn_core=[0.1]*48, attention=[0.1]*16)
    if layers:
        ms.update(projection=[len(t.MAIN)*0.1]*63)
        ms.update({k: [0.1]*len(layers) for k in t.MAIN+t.COMM})
    return dict(number=i, starts=[16000, 32800], lengths=[n-2, 2],
                pre=[0], forward_ms=200., calls=63 if layers else 0,
                layers=layers, ms=ms)


class TimingAudit(unittest.TestCase):
    def setUp(self):
        self.traces = [[sample(i) for i in t.STEPS] for _ in range(4)]

    def test_denominators(self):
        a = t.aggregate(self.traces)
        self.assertEqual(a["event_counts"]["projection"], 4*8*63)
        self.assertAlmostEqual(sum(a["sampled_main_projection_pct"].values()), 100.)
        self.assertAlmostEqual(a["sampled_comm_including_norm_ms_per_layer"], .4)
        self.assertEqual(a["mean_forward_ms"], 200)
        self.assertFalse(a["formal_performance"])

    def test_bad_streams(self):
        for change in (lambda s: s.pop(), lambda s: s.reverse(),
                       lambda s: s[0].update(calls=63),
                       lambda s: s[0]["starts"].__setitem__(1, 32900),
                       lambda s: s[3]["ms"]["q.0"].pop(),
                       lambda s: s[2]["ms"]["q.1"].__setitem__(0, .3),
                       lambda s: s[3]["ms"]["ar1.1"].__setitem__(0, -1.),
                       lambda s: s[5].update(forward_ms=float("nan"))):
            self.setUp()
            change(self.traces[2])
            with self.assertRaises(ValueError):
                t.aggregate(self.traces)
