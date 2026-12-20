import unittest
from types import SimpleNamespace
import timeline24 as t


class Timeline(unittest.TestCase):
    def test_limit(self):
        def event(draft):
            return SimpleNamespace(role="rejected",slot=0,offset=0,width=2,rows=2,start=3,
                                   length=2,mixed=False,draft=draft,accepted=False)
        x,y=[event("abc")]*512,[event("abc")]*512
        y[7]=event("def")
        y[20]=event(None)
        ids=[1]*512
        other=list(ids)
        other[10]=2
        d=t.through(x,y,ids,other)
        self.assertEqual(d["first_output_difference"],11)
        self.assertEqual(d["first_event_difference"]["both_proposed_different"],8)
        self.assertIsNone(d["first_event_difference"]["proposal_presence"])
        self.assertNotIn("abc",repr(d))
        self.assertEqual(t.through(x,y,ids,ids)["first_event_difference"]["proposal_presence"],21)
