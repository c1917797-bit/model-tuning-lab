import unittest

import labels167 as diag


class CheckMixedAnswers(unittest.TestCase):
    def item(self,n,a,b,x=(2,3),y=(2,5)):
        def arm(label,ids):
            return dict(ids=ids,frozen=None,last=label,ending={})
        return dict(ordinal=n,gold="B",A=arm(a,x),B=arm(b,y))

    def test_equal_totals_do_not_erase_regression(self):
        rows=[self.item(11,"B","C"),self.item(12,"A","B")]
        r=diag.summarize(rows,2)
        self.assertIsNone(r["frozen"]["relative_loss_pct"])
        s=r["last_line_diagnostic"]
        self.assertEqual(s["correct"],[1,1])
        self.assertEqual(s["right_to_wrong"],[11])
        self.assertEqual(s["wrong_to_right"],[12])
        self.assertEqual(s["different_labels"],[11,12])
        self.assertEqual([x["first"] for x in r["label_changes"]],[2,2])

    def test_format_not_an_option_change(self):
        rows=[self.item(7,"B",None),self.item(8,None,None)]
        r=diag.summarize(rows,2)
        s=r["last_line_diagnostic"]
        self.assertEqual(s["different_parseability"],[7])
        self.assertEqual(s["different_labels"],[])
        self.assertEqual(s["right_to_wrong"],[7])
        self.assertEqual(s["both_missing"],1)
        self.assertEqual(s["missing"],[1,2])
        e=diag.ending("Example\n\\boxed{B}")
        self.assertTrue(e["has_box"] and e["single_uppercase_choice"])
        self.assertFalse(e["last_parsed"])
        self.assertNotIn("B",e.values())
        self.assertEqual(diag.surface("A\n**Example B**"),"B")
        self.assertIsNone(diag.surface("A or B"))
        self.assertIsNone(diag.surface("EXAMPLE"))

    def test_binding_and_length(self):
        self.assertEqual(diag.divergence([1,2],[1,2,3]),3)
        self.assertIsNone(diag.divergence([0],[0]))
        v=self.item(7,"B","B")
        with self.assertRaises(ValueError):
            diag.summarize([v,v],2)
        with self.assertRaises(ValueError):
            diag.summarize([v],2)
        with self.assertRaises(ValueError):
            diag.summarize([self.item(1,"B",None,(2,),(2,))],1)
