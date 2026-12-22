import unittest

import goal36 as g


class Checkpoint(unittest.TestCase):
    def setUp(self):
        self.docs = g.read_docs()

    def test_receipts(self):
        r = g.summarize(*self.docs)
        self.assertFalse(r["acceptance"])
        for k, s, n, gain in [("Q32",68,22,10.55),("Q64",269,5,13.22)]:
            row=r["diagnostic"][k]
            self.assertEqual(row["eligible"],s)
            self.assertEqual(row["free_exact"],n)
            self.assertAlmostEqual(row["gain_pct"],gain,places=2)

    def test_no_promoting_diagnostic(self):
        self.docs[2]["formal_pairs"]["Q32"]=1
        with self.assertRaises(ValueError):
            g.summarize(*self.docs)

    def test_no_swapping_coverage_counts(self):
        self.docs[2]["paper35"]["sensitivity"]["q32"]["historical_steps"]=70
        with self.assertRaises(ValueError):
            g.summarize(*self.docs)

    def test_output_budget(self):
        self.docs[1]["C_free_q64"]["B"]["wall_s"]*=0.5
        with self.assertRaises(ValueError):
            g.summarize(*self.docs)
