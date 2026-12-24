from copy import deepcopy
import unittest
from response179 import compare,o


class Response(unittest.TestCase):
    def setUp(self):
        keys=list(o.fc.KEYS)
        self.key=keys[4]
        self.a=dict(order=keys[2:],start={k:i for i,k in enumerate(keys[2:])},
                    rows={k:dict(ids=[5]*512,widths=[1]+[2]*255+[1],request=k,cached=0) for k in keys},
                    frames=[[0,0,32,64] for _ in range(330)])
        self.b=deepcopy(self.a)
        self.b["rows"][self.key]["ids"][125]=6
        self.c=deepcopy(self.b)

    def test_control_does_not_clear_free(self):
        r=compare(self.a,self.b,self.c)
        self.assertEqual((r["matched_tokens"],r["full_changed_streams_reproduced"]),(16384,1))
        self.assertTrue(r["response_control_exact"])
        self.assertFalse(r["free_all_ids_equal"] or r["formal"] or r["worker_state_proven"])

    def test_same_first_change_wrong_suffix(self):
        self.c["rows"][self.key]["ids"][-1]=41
        r=compare(self.a,self.b,self.c)
        self.assertTrue(r["first_change_records_equal"])
        self.assertFalse(r["response_control_exact"])
        self.assertEqual(r["full_changed_streams_reproduced"],0)

    def test_geometry_and_width(self):
        c=deepcopy(self.c)
        c["frames"][-1][2]=30
        self.assertFalse(compare(self.a,self.b,c)["response_control_exact"])
        self.c["rows"][self.key]["widths"]=[1,1]+[2]*255
        self.assertFalse(compare(self.a,self.b,self.c)["response_control_exact"])

    def test_apc_or_request(self):
        for name,val in (("cached",123),("request","other"),("ids",[4]*511)):
            bad=deepcopy(self.c)
            bad["rows"][self.key][name]=val
            with self.assertRaises(ValueError):
                compare(self.a,self.b,bad)


if __name__=="__main__":
    unittest.main()
