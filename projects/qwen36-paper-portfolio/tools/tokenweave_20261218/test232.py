"""Offline contract tests. These do not assert NPU correctness."""
import unittest
from copy import deepcopy
from review232 import compare
from witness231 import layout,signature


class TestWitness(unittest.TestCase):
    def test_prefill_is_not_full_sequence(self):
        frame=(10,"a",[(1,100,0,0),(0,0,1,1)],0,[])
        later=(10,"a",[(1,100,0,0),(0,0,1,2)],0,[])
        self.assertEqual(layout(frame),layout(later))
        self.assertNotEqual(layout(frame),layout((*frame[:3],896,[])))

    def test_compare_all_fields(self):
        row=dict(ids=[12],finish="stop",text="A",correct=True)
        for k,v in dict(ids=[13],finish="length",text="B",correct=False).items():
            self.assertNotEqual(signature(row),signature(dict(row,**{k:v})))

    def test_native_alignment(self):
        a={j:([1],"stop") for j in range(384)}
        b=deepcopy(a)
        b[4]=([2],"stop")
        p=dict(changed=[4],differences={},reproduced=[4],exact=384,full_steps=True)
        self.assertEqual(compare(a,b,b,p,[4])["output_tokens"],384)
        for other,proof,selected in [(a,p,[4]),(b,p,[8]),(b,dict(p,full_steps=False),[4]),
            (b,dict(p,changed=[4,4]),[4]),(b,dict(p,reproduced=[]),[4]),
            ({**b,4:([2],"length")},p,[4])]:
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                compare(a,b,other,proof,selected)


if __name__=="__main__":
    unittest.main()
