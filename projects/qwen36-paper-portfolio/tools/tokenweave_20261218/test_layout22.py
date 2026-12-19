import unittest
from layout22 import KEYS, profile, matched


class Layout(unittest.TestCase):
    def test_all_prompts_including_later_difference(self):
        rows=[dict(ids=[11]*512,request=k,cached=0) for k in KEYS]
        seq=[dict(z) for z in rows]
        x={k:dict(hidden="x",logits="y",choice="a",request=k,history=[(0,65536,0)],
                  shape=(1,),flat=0) for k in KEYS}
        y={k:dict(v) for k,v in x.items()}
        y[KEYS[6]].update(choice="b",hidden="z",logits="z")
        seq[6]["ids"]=[12]*512
        seq[14]["ids"]=[11]*511+[12]
        q=profile(dict(rows=rows),dict(rows=seq),dict(records=x),dict(records=y))
        self.assertEqual(q["last_row_and_shape_same"]["total"],32)
        self.assertEqual(q["all"]["full_diff"],2)
        self.assertEqual(q["all"]["first_diff"],1)
        self.assertEqual(q["same_logits"]["full_diff"],1)
        self.assertEqual(matched({"A1":rows},rows,seq,[])["request-04"],
                         [["A1","new_A"],["new_B"]])
        seq[6]["request"]="other"
        with self.assertRaises(ValueError):
            matched({},rows,seq,[])
