import unittest
from types import SimpleNamespace
import pair135 as p


class Audit(unittest.TestCase):
    def test_prefill(self):
        frames = [[("a",16128,8064,0)], [("a",24192,8064,0)],
                  [("b",33000,2,1),("a",32256,512,0)]]
        raw = p.chunks({"layout":frames},"a",0)
        self.assertEqual(raw[-1],dict(start=32256, step=3, rows=512, offset=2, slot=1,total=514))
        with self.assertRaises(ValueError):
            p.chunks({"layout":frames[:-1]},"a",0)
        with self.assertRaises(ValueError):
            p.chunks({"layout":frames[1:]},"a",0)

    def test_draft_is_not_emitted_token(self):
        def arm(x,step):
            seq = [SimpleNamespace(step=step+3,slot=1,offset=2,rows=64,width=32,
                                   mixed=False,role="rejected",draft="equal")]*512
            return dict(layout=[[]]*step+[[("a",16128,8064,0)], [("a",24192,8064,0)],
                                          [("a",32256,512,0)]],
                        events=[seq],rows=[dict(ids=[1]*125+[x]+[3]*386)])
        z = p.compare([arm(3,8),arm(2,7)],"a",0,126,[8,7])
        self.assertEqual(z["first_native_output_split"],126)
        self.assertTrue(z["equal_prefix"])
        self.assertTrue(z["same_proposal_at_position"])
        self.assertFalse(z["same_token"])
        self.assertIsNone(z["first_proposal_field_change"])


if __name__ == "__main__":
    unittest.main()
