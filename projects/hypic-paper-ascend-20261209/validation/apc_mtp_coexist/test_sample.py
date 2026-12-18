import unittest
from q38_sample import digest, describe
from audit_sample import validate


class Probe(unittest.TestCase):
    def test_padding_and_reject(self):
        r = describe([0,1,1], [6,7], [[3,-1],[6,9],[8,-1]], 100)
        self.assertEqual([x[:2] for x in r], [[1,None],[2,True],[1,False]])
        self.assertEqual(r[1][3], digest([6,9]))
        for output in ([[6,-1]], [[9,9]], [[-1,4]]):
            with self.assertRaises(ValueError):
                describe([1],[6],output,100)

    def test_chain(self):
        keys = list(range(34))
        rows = []
        cases = {i:dict(ids=[6]*512,widths=[1]+[2]*255+[1]) for i in keys}
        for key in keys:
            def add(row, out):
                rows.append(dict(rows=[row], results=out))
            add([key, 32767,1,0], describe([0],[],[[6]],100))
            for start in range(32768,33280,2):
                add([key,start,2,1],describe([1],[6],[[6,6]],100))
        rows[1]["rows"].append([2,16128,896,0])
        rows[1]["results"].extend(describe([0],[],[[7]],100))
        self.assertEqual(validate(rows,cases,set(keys[2:]))["sampled_http_tokens"],34*512)
        rows[7]["results"][0][-1] = "bad"
        with self.assertRaises(ValueError):
            validate(rows,cases,set(keys[2:]))
