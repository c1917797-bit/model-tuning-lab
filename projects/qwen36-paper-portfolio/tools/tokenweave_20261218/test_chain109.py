import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import os

import chain109 as c
import read109 as r


def fixture():
    x=["9"*64]*25
    slots=[dict(slot=j,width=w,first=2*j,n=32811+j,key=j,value=2*j,
                table=j,query=x[2*j:2*j+w],score=x[2*j:2*j+w])
           for j,w in enumerate([2]*12+[1])]
    return dict(layer=3,mask=77,slots=slots,snap={"query":x,"score":x},
                replay=[{"score":[]} for i in range(3)])


class TestReader(unittest.TestCase):
    def test_slot11(self):
        a,b=fixture(),fixture()
        b["slots"][11]["score"][1]="7"*64
        b["slots"][7]["value"]=1
        self.assertEqual(r.compare(a,b),dict(score=[23],query=[],value=[7],table=[],key=[]))

    def test_mask(self):
        b=fixture()
        b["mask"]=3
        with self.assertRaises(ValueError):
            r.compare(fixture(),b)

    def test_singleton(self):
        b=fixture()
        b["slots"][-1]["width"]=2
        with self.assertRaises(ValueError):
            r.compare(fixture(),b)

    def test_missing(self):
        a=fixture()
        self.assertEqual(r.detail(a,False)["replayed"],1)
        with self.assertRaises(ValueError):
            r.detail(a,True)
        a["replay"][1]["score"]=[25]
        with self.assertRaises(ValueError):
            r.detail(a,False)

    def test_group(self):
        a=fixture()
        a["snap"]["o_norm"]=a["snap"]["score"]
        others=[deepcopy(a) for i in range(4)]
        others[2]["snap"]["o_norm"][12]="0"*64
        self.assertEqual(r.check_group(others),{"o_norm":[12]})
        with self.assertRaises(ValueError):
            r.check_group(others[:3])

    def test_anchor(self):
        with self.assertRaises(ValueError):
            c.render(b"wrong")

    @patch.dict(os.environ, {"Q38_WEAVE_DIR":"test"})
    def test_select(self):
        ctx=SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="NONE"))
        rows=[(i,32801,2) for i in range(12)]
        scope={"_os41":os}
        exec(c.tap69.LIVE+c.LIVE,scope)
        pick=scope["_mode109"]
        self.assertIsNone(pick(ctx,rows))
        self.assertEqual(pick(ctx,rows+[(12,32800,1)]),"chain")
        self.assertEqual(pick(ctx,rows+[(12,16128,7168)]),"mixed")
        scope["_done109"].add("mixed")
        self.assertIsNone(pick(ctx,rows+[(12,16128,7168)]))
        ctx.capturing=True
        self.assertIsNone(pick(ctx,rows+[(12,32800,1)]))


if __name__=="__main__":
    unittest.main()
