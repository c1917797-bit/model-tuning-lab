import unittest
from prefix22 import eligible, compare, frame_key, free


class TestPrefix(unittest.TestCase):
    def test_limit(self):
        e=free.obs.Event(3,6,2,7,30,False,"accepted","a",True,65537,2)
        x=[e]*512
        y=x[:]
        y[1]=e._replace(draft="b")
        y[2]=e._replace(slot=9,role="rejected",accepted=False)
        self.assertEqual(compare(x,y,2),dict(placement=None,role=None,acceptance=None,draft=2))
        self.assertEqual(compare(x,y,None),dict(placement=3,role=3,acceptance=3,draft=2))
        with self.assertRaises(Exception):
            compare(x,y[:-1],123)

    def test_geometry(self):
        p=("one",0,7168,0)
        q=("two",65536,2,1)
        self.assertTrue(eligible([p,q]))
        self.assertFalse(eligible([p]))
        self.assertFalse(eligible([p,("two",65536,1,0)]))
        self.assertNotEqual(frame_key([p,q]),frame_key([q,p]))


if __name__=="__main__":
    unittest.main()
