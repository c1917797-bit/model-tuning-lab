"""Host contracts for the full and three-piece S48 BF16 observations."""
import copy
import unittest

import flux48 as f


def sample(geom):
    step, layer, n = geom
    rows = []
    for op in f.PROJECTIONS:
        for mode, counts in f.cuts(n).items():
            for i, size in enumerate(counts):
                rows.append(dict(op=op,mode=mode,part=i,rows=size,local=[0,0,True],
                                 control=[0,0,True],fused=[[0,0,True],[0,0,True]],
                                 repeat=[0,0,True]))
    return dict(step=step,layer=layer,rows=n,samples=[],records=rows,
                complete=True,trace="paired_boundary")


class Check(unittest.TestCase):
    def setUp(self):
        self.geom=f.FRAMES[0]
        self.sample=sample(self.geom)

    def test_inventory(self):
        for geom,k in zip(f.FRAMES,(2304,2304,2688,2304)):
            self.assertEqual(f.cuts(geom[2])["pieces"],[k,k,geom[2]-2*k])
            data=list(f.inspect_frame(sample(geom),geom))
            self.assertEqual(len(data),8)
            self.assertEqual([x for x,_ in data],["o_whole"]+["o_pieces"]*3+
                             ["down_whole"]+["down_pieces"]*3)
            self.assertTrue(all(x["comparable"] and x["equal"] for _,x in data))

    def test_control_separate(self):
        for key in ("local","control"):
            frame=copy.deepcopy(self.sample)
            frame["records"][0][key]=[1,1,True]
            detail=next(f.inspect_frame(frame,self.geom))[1]
            self.assertFalse(detail["comparable"])
            self.assertTrue(detail["equal"])

    def test_numerical_rejection(self):
        for change in ([1,1,True],[0,0,False]):
            for arm in (0,1):
                frame=copy.deepcopy(self.sample)
                frame["records"][0]["fused"][arm]=change
                frame["records"][0]["repeat"]=change
                result=next(f.inspect_frame(frame,self.geom))[1]
                self.assertFalse(result["equal"])
                self.assertFalse(result["stable"])
                self.assertTrue(result["comparable"])

    def test_missing_repetition(self):
        self.sample["records"][-1]["fused"].pop()
        with self.assertRaises(ValueError):
            list(f.inspect_frame(self.sample,self.geom))

    def test_invalid_geometry(self):
        self.sample["records"][4]["rows"]-=1
        with self.assertRaises(ValueError):
            list(f.inspect_frame(self.sample,self.geom))
        for report in ([1,0,True],[0,1,False],[0,0,1],[5121,1,True]):
            with self.assertRaises(ValueError):
                f.codes(report,100)


if __name__=="__main__":
    unittest.main()
