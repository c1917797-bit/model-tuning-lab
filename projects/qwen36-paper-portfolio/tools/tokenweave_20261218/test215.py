import unittest
from proof215 import ORDER,summarize


def data():
    return [dict(k=k,i=i,count=90 if i==122 else 384,old=2,recovered=1,introduced=1,
                 unresolved=1,different=2,lost=[]) for k,i in (*ORDER,(32,17),(64,17))]


class TrialSet(unittest.TestCase):
    def test_denominators(self):
        r=summarize(data())
        self.assertEqual(r["profiles"][64]["count"],768)
        self.assertEqual(r["profiles"][32]["count"],1626)
        self.assertEqual(r["profiles"][32]["different"],10)
        self.assertFalse(r["lossless"])

    def test_duplicate(self):
        rows=data()
        rows[-1]=rows[-2]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_net_is_not_recovery(self):
        for key in ("count","old","unresolved","introduced","recovered","different"):
            rows=data()
            rows[0][key]+=1
            with self.assertRaises(ValueError):
                summarize(rows)
