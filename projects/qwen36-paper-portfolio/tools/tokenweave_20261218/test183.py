from hashlib import sha256
import unittest

import format183 as f
from mmlu159 import strict_line


class Formatting(unittest.TestCase):
    def item(self,text,missing,last,why="stop",correct=False):
        return dict(text=sha256(text.encode()).hexdigest(),finish=why,
                    missing=missing,last=last,correct=correct)

    def test_summary_separates_rejected_and_truncated(self):
        rows=[("explanation\nAnswer: C",True,True,"stop",False),
              ("work\n**A**",True,None,"length",False),
              ("B. text\nD",False,False,"stop",True),
              ("**A**",True,False,"stop",False),
              ("text\n\\boxed{A}",True,None,"stop",False),
              ("",True,None,"stop",False)]
        d=f.summary([(r[0],r[3]) for r in rows],[self.item(*r) for r in rows],strict_line)
        self.assertEqual(d["histogram"],dict(strict_final_after_text=1,length=1,
            accepted=1,strict_final_only=1,boxed_final=1,empty=1))
        self.assertEqual(d["totals"]["correct"],1)
        self.assertEqual(d["totals"]["strict_correct_in_missing"],1)
        self.assertEqual(d["totals"]["missing"],5)
        self.assertFalse(d["lossless"])

    def test_no_drift(self):
        text="Explanation\nD"
        for score in [self.item(text,False,True),self.item("else",True,True),
                      self.item(text,True,None),self.item(text,True,True,"length")]:
            with self.assertRaises(ValueError):
                f.summary([(text,"stop")],[score],strict_line)

    def test_template(self):
        suffix="<|im_start|>assistant\n<think>\n\n</think>\n"
        text="<|im_start|>user\nA. a\nB. b\nC. c\nD. d\nAnswer:<|im_end|>"+suffix
        class Tokenizer:
            def decode(self,ids,**kw):
                return text if ids==1 else "<think>"
        self.assertEqual(f.prompt_stats(Tokenizer(),[1,2]),dict(count=2,assistant=1,
            empty_closed_think=1,open_think=1,ends_answer=1,options=1))

    def test_empty_and_short(self):
        for answers in ([],[("A","stop")]):
            with self.assertRaises(ValueError):
                f.summary(answers,[],strict_line)
