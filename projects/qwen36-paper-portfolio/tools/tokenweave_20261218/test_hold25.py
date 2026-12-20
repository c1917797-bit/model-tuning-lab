import unittest
import hold25 as h


def history(ds):
    data=[]
    for i,d in enumerate(ds):
        data.append((i*7168,7168,0,d,d+7168,1))
    n=7168*len(ds)
    while n<65536:
        m=min(65536-n,4096)
        data.append((n,m,0,0,m,1))
        n+=m
    return data


class TestHold(unittest.TestCase):
    def test_no_future(self):
        ds=[20,20,19,18,18,17,17,16,17]
        result=h.decide(history(ds))
        self.assertEqual([x["two"] for x in result.values()],[0,0,1,2,2,0,0,1,0])
        for i in range(len(ds)):
            self.assertEqual(list(h.decide(history(ds[:i])).items()),list(result.items())[:i])

    def test_separate_provisional(self):
        r=h.decide(history([20,19,18,18,17]))
        self.assertEqual([x["one"] for x in r.values()],[0,1,2,2,0])
        self.assertEqual([x["two"] for x in r.values()],[0,0,0,0,1])

    def test_select_unpaired(self):
        rows=h.selection(dict(A=h.decide(history([20,20,18,18])),R=h.decide(history([20,20,20]))))
        self.assertEqual([(k,list(v)) for k,v in rows],[(14336,["A","R"]),(21504,["A"])])

    def test_reset_after_ineligible(self):
        r=h.decide(history([20,20,66,18,17,17,16]))
        self.assertEqual([x["two"] for x in r.values()],[0,0,0,0,0,0,1])
        with self.assertRaisesRegex(ValueError,"incomplete prompt"):
            h.decide(history([20,20])[:-1])
