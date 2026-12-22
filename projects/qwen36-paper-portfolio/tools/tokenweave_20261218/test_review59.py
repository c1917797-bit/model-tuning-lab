from types import SimpleNamespace
import unittest
from review59 import FIELDS,profiles


def observation():
    sample=[dict(step=i,flat=22,width=123,**{k:i for k in FIELDS}) for i in range(512)]
    return SimpleNamespace(arm={"layout":[["req"]]},focus=sample)


class ControlTest(unittest.TestCase):
    def test_exact_and_branches(self):
        a,b,c=observation(),observation(),observation()
        a.focus[494]["hidden"]="a"
        b.focus[495]["hidden"]="b"
        c.focus[496]["hidden"]="c"
        a.focus[505]["hidden"]="a"
        b.focus[505]["hidden"]="b"
        out=profiles((a,b,c))
        self.assertEqual(out["positions"]["hidden"],dict(native_only=[495],C_only=[496],
                            resident_only=[497],all_distinct=[506]))
        self.assertEqual(out["all_three_equal_positions"]["hidden"],508)
        self.assertEqual(out["all_three_equal_positions"]["logits"],512)

    def test_bad_geometry(self):
        for key in ("step","flat","width"):
            a,b,c=observation(),observation(),observation()
            c.focus[494][key]+=1
            with self.assertRaises(ValueError):
                profiles((a,b,c))
        for change in (lambda x:x.focus.pop(),lambda x:x.arm["layout"].clear()):
            a,b,c=observation(),observation(),observation()
            change(a)
            with self.assertRaises(ValueError):
                profiles((a,b,c))
