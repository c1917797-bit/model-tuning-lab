import copy
import unittest
from overlap267 import verify
from review264 import compare


class Transport(unittest.TestCase):
    @staticmethod
    def sample():
        rows=[]
        traces=[]
        for i in range(32):
            rows.append(dict(key=i,request_sha256=str(i),submit_ns=3,done_ns=1000))
            traces.append(dict(key=i,body=str(i),tid=i+1,start=4,accepted=5,begin=6,
                               prefix=10+i,suffix=51+3*i,end=52+3*i,mss=1436,
                               size=250000,prefix_bytes=16384,buffer=16384))
        return traces,rows

    def test_trace(self):
        a,b=self.sample()
        self.assertEqual(verify(a,list(range(32)),b,1),144)
        for key,bad in (("tid",1),("body","wrong"),("accepted",7),("prefix_bytes",1),
                        ("buffer",32768),("suffix",50),("begin",4),("prefix",99),("mss",1460)):
            c=copy.deepcopy(a)
            c[3][key]=bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify(c,list(range(32)),b,1)

    def test_http_overlap(self):
        a,b=self.sample()
        b[4]["done_ns"]=103
        with self.assertRaises(ValueError):
            verify(a,list(range(32)),b,1)


class Grades(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(ordinal=i,ids=str(i),length=2,finish="stop",missing=False,correct=True,last=True)
                   for i in range(384)]
        self.frames=[dict(request=str(i),first=i*32,prefill=[(32,8000,0,0)],gap=0) for i in range(12)]

    def test_regression(self):
        changed=copy.deepcopy(self.rows)
        changed[13].update(ids="new",correct=False,missing=True,last=False,length=12)
        layout=copy.deepcopy(self.frames)
        layout[0]["prefill"]=[(1,250,0,0),(31,7750,1,2)]
        data=compare(self.rows,changed,self.frames,layout)
        self.assertEqual(data["exact"],383)
        self.assertEqual(data["coverage"]["different"]["questions"],32)
        self.assertEqual(data["coverage"]["same"]["changed"],0)
        self.assertEqual(data["alternate_losses"],[13])
        self.assertTrue(data["grades"][0]["missing"])
        self.assertFalse(data["grades"][0]["same_prefill"])

    def test_reject_incomplete_or_drift(self):
        for name,val in (("ordinal",0),("correct",False)):
            c=copy.deepcopy(self.rows)
            c[11][name]=val
            with self.assertRaises(ValueError):
                compare(self.rows,c,self.frames,self.frames)
        with self.assertRaises(ValueError):
            compare(self.rows,self.rows[:-1],self.frames,self.frames)
