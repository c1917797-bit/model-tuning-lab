from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mmlu165 as m


class TestReports(unittest.TestCase):
    def test_exact_response(self):
        item=dict(ordinal=1483,ids="hash",text="A",finish="stop")
        self.assertTrue(m.match(item,item))
        for key in ("text","ids","finish"):
            self.assertFalse(m.match(item,dict(item,**{key:"other"})))
        with self.assertRaises(ValueError):
            m.match(item,dict(item,ordinal=1484))

    def test_only_one_complete_copy(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            old,new=d/"old",d/"new"
            def get():
                return m.locate(old,new,32,14)
            with self.assertRaises(ValueError):
                get()
            x=new/"32/part-014"
            x.mkdir(parents=True)
            with self.assertRaises(ValueError):
                get()
            (x/"results.sha256").touch()
            self.assertEqual(get(),(x,True))
            (old/"part-014").mkdir(parents=True)
            with self.assertRaises(ValueError):
                get()

    def test_independent_rules(self):
        a=dict(ids="x",frozen=None,last_line_diagnostic=True)
        b=dict(ids="y",frozen=None,last_line_diagnostic=False)
        out=m.extra.aggregate([(1483,a,b)])
        self.assertIsNone(out["frozen"]["relative_loss_pct"])
        self.assertEqual(out["last_line_diagnostic"]["right_to_wrong"],[1483])
        self.assertEqual(out["different"],[1483])
