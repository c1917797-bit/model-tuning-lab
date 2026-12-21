"""Independent historical pair checks, using synthetic token IDs only."""
from unittest import TestCase
import case27 as c


class Positions(TestCase):
    def fixtures(self):
        a=[1]*512
        m=list(a)
        m[26]=3
        v=list(m)
        v[159]=5
        return dict(A1=a,measure=m,verify=v,ordered=m)

    def test_splits(self):
        x=c.compare(self.fixtures(),27)
        self.assertEqual(x["ordered"]["first_vs_V"],160)
        self.assertIsNone(x["ordered"]["first_vs_M"])
        self.assertTrue(x["ordered"]["same_alternative"])

    def test_alt_must_match(self):
        d=self.fixtures()
        d["measure"][26]=2
        with self.assertRaises(ValueError):
            c.compare(d,27)

    def test_port_only(self):
        doc=dict(port=9021,pins={"model":1},argv=["serve","--port","9021"],base_env_sha="same")
        other=dict(doc,port=9022,argv=["serve","--port","9022"])
        self.assertEqual(c.core(doc),c.core(other))
        self.assertNotEqual(c.core(doc),c.core(dict(other,pins={"model":2})))
        with self.assertRaises(ValueError):
            c.core(dict(other,port=1234))
