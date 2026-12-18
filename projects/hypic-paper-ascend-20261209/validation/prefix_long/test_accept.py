"""Negative controls use synthetic metadata only, never on-host prompts."""
import unittest
from accept import accept
from audit_aligned import compare, diff


def exact():
    return dict(first_schedule_difference=None,first_difference=None,same_ids_and_finish=True,
                lengths=[1024,1024],finish=["length","length"],first_logits_difference=None,
                states={32768:dict(changed=0),16384:dict(changed=0)})


def fixture():
    ids=list(range(24,32))
    return dict(cohorts=[ids[:4],ids[4:]],cold=exact(),split_cold=exact(),split_hot=exact(),
                paired={str(i):exact() for i in ids},waves={"wave-"+str(i):exact() for i in ids})


class TestGate(unittest.TestCase):
    def test_exact(self):
        accept(fixture())

    def test_differences(self):
        for key,value in (("first_schedule_difference",44),("first_difference",490),
                          ("finish",["stop","length"]),("lengths",[2,3]),
                          ("first_logits_difference",5),("same_ids_and_finish",False)):
            data=fixture()
            data["waves"]["wave-24"][key]=value
            with self.assertRaises(ValueError):
                accept(data)

    def test_missing(self):
        data=fixture()
        del data["paired"]["31"]
        with self.assertRaises(ValueError):
            accept(data)
        data=fixture()
        data["split_cold"]["states"][16384]["changed"]=1
        with self.assertRaises(ValueError):
            accept(data)
        data=fixture()
        del data["cohorts"]
        with self.assertRaises(ValueError):
            accept(data)

    def test_indices(self):
        self.assertEqual(diff([1,2,3],[1,2]),3)
        self.assertEqual(diff([4],[5]),1)
        self.assertIsNone(diff([1,2],[1,2]))
        a=dict(ids=[1,2],states=[],steps=[(1,[],0),(2,[],0)],top={},finish="length")
        b=dict(a,finish="stop")
        self.assertFalse(compare(a,b)["same_ids_and_finish"])


if __name__=="__main__":
    unittest.main()
