import unittest
from copy import deepcopy
import tree_path23 as audit


class TreePath(unittest.TestCase):
    def setUp(self):
        self.keys=list(range(32))
        self.classes=[0,1,2,3,4,0,6,7,3,2,10,6]
        def row():
            return dict(loc=dict(local=0,row=0,length=7200,total=7200,split=False),
                        inputs=[1]*4,local_sums=[2]*4,reduced=3)
        self.left={(k,p):row() for k in self.keys for p in audit.probe.fx.ANCHORS23}
        self.right=deepcopy(self.left)

    def test_equivalent_zone(self):
        row=self.right[0,0]
        row["loc"].update(local=3000,row=3000)
        another=self.right[1,65535]
        another["loc"].update(local=600,row=600)
        another["reduced"]=5
        a=audit.compare_rows(self.left,self.right,self.keys,self.classes,{1},{1})
        self.assertEqual(a["counts"]["all"]["different_zone_same_tree"],1)
        self.assertEqual(a["counts"]["all"]["other_tree_other_output"],1)
        self.assertEqual(a["counts"]["all"]["same_tree_same_output"],383)
        self.assertEqual(a["requests_with_all_reduce_difference"],1)

    def test_detect_upstream(self):
        row=self.right[0,0]
        row["inputs"][1]=0
        row["reduced"]=1
        self.right[0,65535]["local_sums"][2]=3
        a=audit.compare_rows(self.left,self.right,self.keys,self.classes,set(),set())
        self.assertEqual(a["counts"]["all"]["matched_gemm"],382)
        self.assertEqual(a["requests_with_all_reduce_difference"],0)
        del self.left[1,0]
        with self.assertRaises((ValueError,RuntimeError)):
            audit.compare_rows(self.left,self.right,self.keys,self.classes,set(),set())

    def test_wrong_split(self):
        self.right[1,0]["loc"].update(local=256,length=2304,split=True)
        a=audit.compare_rows(self.left,self.right,self.keys,self.classes,set(),set())
        self.assertEqual(a["counts"]["all"]["split_changes_signature"],1)
