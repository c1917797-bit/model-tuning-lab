"""No MAIN or NPU access. Test native controls, including when to omit 892."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import control345 as c


class Controls(unittest.TestCase):
    def test_capacity_counterfactual(self):
        for ok,ordered,expected in [(False,True,True),(False,False,False),(True,True,False)]:
            self.assertEqual(c.need_aligned(dict(response_control_exact=ok,same_observed_order=ordered)),
                             expected)

    def test_automatic_size(self):
        with patch.object(c,"CAP",return_value=924):
            self.assertEqual(c.natural_pool(None,64,924),924)
            with self.assertRaises(ValueError):
                c.natural_pool(None,64,892)
        with patch.object(c,"CAP",return_value=None):
            self.assertIsNone(c.natural_pool(None,32,None))

    def test_native_argv(self):
        for k,pool in [(32,None),(64,924)]:
            t = SimpleNamespace(k=k,h=SimpleNamespace(BASE="ascend"))
            plan = {"runtime":{"common_server":"sealed"}}
            original = ["serve"] + ([c.n.OPTION,"924"] if k==64 else [])
            for plugins,ok in [("ascend,q38_wave",True),("ascend,q38_wave,q38_weave",False)]:
                with patch.object(c,"ENTRY",return_value=({"argv":original},dict(VLLM_PLUGINS=plugins))), \
                     patch.object(c,"profile",return_value="sealed") as inspect:
                    args = t,plan,None,1234,None,None,(None,None,pool)
                    if ok:
                        spec,_ = c.natural_entry(*args)
                        self.assertEqual(spec["argv"],["serve"])
                        self.assertTrue(spec["automatic_pool"])
                        inspect.assert_called_once_with(["serve"],k)
                    else:
                        with self.assertRaises(ValueError):
                            c.natural_entry(*args)


if __name__ == "__main__":
    unittest.main()
