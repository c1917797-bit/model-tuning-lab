"""Synthetic event dependencies, with the original trace key convention."""
import unittest

import lead66 as l


def events():
    e = {"attention.start":0., "attention.end":8.}
    for i in range(3,6):
        pref = f"{i}/"
        for j in range(3):
            e[pref+f"o.{j}.start"] = 10.+j
            e[pref+f"o.{j}.end"] = 11.+j
            e[pref+f"ar1.{j}.end"] = 11.5+j
            e[pref+f"mlp.{j}.end"] = 14.+j
            e[pref+f"ar2.{j}.end"] = 14.5+j
            e[pref+f"wait.{j}.start"] = 13.+j
            e[pref+f"wait.{3+j}.start"] = 16.+j
        e[pref+"gdn.start"] = 21.
        e[pref+"gdn.end"] = 25.
    return e


class TestLead(unittest.TestCase):
    def test_layout(self):
        for n in range(7168,8065,2):
            bounds = l.boundaries(n)
            k = l.width(n)
            self.assertEqual(bounds["zoned"][0],(11*n+11)//12+k//12)
            self.assertEqual(bounds["contiguous"],(k,2*k,n))
        with self.assertRaises(ValueError):
            l.boundaries(7171)

    def test_last_piece_barrier(self):
        e = events()
        self.assertEqual(l.replay(e,3,(0.,0.,0.)),0.)
        self.assertEqual(l.replay(e,3,(8.,8.,0.)),2.)
        self.assertEqual(l.replay(e,3,(8.,0.,0.)),1.)
        with self.assertRaises(ValueError):
            l.replay(e,3,(8.,8.,1.))

    def test_slow_communication(self):
        e = events()
        e["3/ar1.0.end"] = 19.
        e["3/ar1.1.end"] = 20.
        e["3/ar1.2.end"] = 21.
        # The first wait may benefit, but subsequent dependencies still bind.
        e["3/ar2.0.end"] = 22.
        e["3/ar2.1.end"] = 23.
        e["3/ar2.2.end"] = 24.
        for j in range(3):
            e[f"3/wait.{j}.start"] = 13.+j
            e[f"3/mlp.{j}.end"] = 20.+j
            e[f"3/wait.{j+3}.start"] = 22.+j
        self.assertGreaterEqual(l.replay(e,3,(8.,8.,0.)),2.)

    def test_cycles(self):
        delta = l.ranks(events(),7176)
        self.assertGreater(delta["zoned"],4.)
        self.assertLess(delta["zoned"],delta["contiguous"])
        self.assertEqual(delta["early_two"],10.)
