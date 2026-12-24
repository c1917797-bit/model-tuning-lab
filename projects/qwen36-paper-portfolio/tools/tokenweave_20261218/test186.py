import unittest
from pair186 import compare, describe


def row(j,text,*,last=None,reason="stop",missing=True,correct=False):
    item=dict(ordinal=j,request="request",ids=text,text=text,finish=reason,
              correct=correct,missing=missing,last=last)
    return dict(item,**describe(text,item))


class Grading(unittest.TestCase):
    def test_article_is_only_a_flag(self):
        x=row(1,"A blue sky.\nAnswer: D",missing=False,last=True)
        self.assertTrue(x["a_word"] and x["conflict"])
        self.assertEqual((x["first"],x["final"]),("A","D"))
        self.assertFalse(x["correct"])

    def test_truncation_cannot_pass_even_with_letter(self):
        a=row(1,"Reason.\nB",last=True)
        b=row(1,"Other.\nB",reason="length")
        c=compare([a],[b])
        self.assertEqual(c["diagnostic_ordinals"],{"correct_to_length":[1]})
        self.assertEqual(c["groups"]["changed_both_first_missing"],1)
        self.assertFalse(c["lossless"] or c["acceptance"])

    def test_do_not_net_losses(self):
        x=[row(1,"One\nB",last=True),row(2,"Two\nA",last=False)]
        y=[row(1,"Three\nA",last=False),row(2,"Four\nB",last=True)]
        self.assertEqual(compare(x,y)["diagnostic_ordinals"],{"explicit_loss":[1],"explicit_gain":[2]})

    def test_both_length(self):
        x,y=[row(2,v,reason="length") for v in ("Explanation","Alternate")]
        self.assertEqual(compare([x],[y])["diagnostic_ordinals"],{"both_length":[2]})

    def test_same_letter_is_not_exact(self):
        x,y=[row(2,v,last=True) for v in ("Explanation\nA","Alternate\nAnswer: A")]
        c=compare([x],[y])
        self.assertEqual(c["groups"]["changed_same_explicit"],1)
        self.assertEqual(c["different_ids"],[2])

    def test_frozen_loss_independent(self):
        a=row(12,"A",last=True,missing=False,correct=True)
        b=row(12,"Reason\nA",last=True)
        c=compare([a],[b])
        self.assertEqual(c["frozen_lost"],[12])
        self.assertEqual(c["diagnostic_ordinals"],{})

    def test_invalid_grade_or_binding(self):
        with self.assertRaises(ValueError):
            row(1,"A\nAnswer: D",missing=False,correct=True,last=True)
        a=row(3,"Unclear")
        for b in (dict(a,ordinal=7),dict(a,request="other"),dict(a,text="other")):
            with self.assertRaises(ValueError):
                compare([a],[b])
        with self.assertRaises(ValueError):
            compare([a,a],[a,a])
