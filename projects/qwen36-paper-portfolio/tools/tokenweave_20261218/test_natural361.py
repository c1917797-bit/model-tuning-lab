"""Only synthetic tokens and command arguments, no runtime or lease."""
from copy import deepcopy
import unittest

from natural361 import binding, classify, n, observed
from test_holdout343 import stream


def entries():
    old = dict(pool=892, intent="control", profile=64, arm="native", formal=False,
               port=4321, argv=["serve","--port","4321","--tp","4", n.OPTION,"892"],
               order_hash="seq", source="receipt", plugins={"tw_wave.py":"hash"},
               base_env="base", common="frozen",
               plugin_env={"VLLM_PLUGINS":"ascend,q38_wave"})
    spec = dict(deepcopy(old),pool=924,port=4322,argv=["serve","--port","4322","--tp","4"])
    return old,spec


class Natural(unittest.TestCase):
    def test_only_capacity_and_port(self):
        old,spec = entries()
        self.assertEqual(binding(old,spec)["order"],"seq")
        for field in ("port","order_hash","pool","source","base_env","common","intent","plugins"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                binding(old,dict(spec,**{field:"different"}))
        for bad in [spec["argv"][:-1]+["2"],spec["argv"]+[n.OPTION,"924"]]:
            with self.assertRaises(ValueError):
                binding(old,dict(spec,argv=bad))
        with self.assertRaises(ValueError):
            binding(old,dict(spec,plugin_env=dict(VLLM_PLUGINS="ascend,q38_weave,q38_wave")))

    def test_partial_and_complete(self):
        a,b = stream(),stream()
        x,y,z,t,u,v = a["order"][:6]
        for k in (x,y,z,t,u):
            b["rows"][k]["ids"][3] = 100
        d = deepcopy(b)
        for k in (x,t):
            d["rows"][k]["ids"][3] = a["rows"][k]["ids"][3]
        d["rows"][t]["ids"][4] = 101
        d["rows"][y]["ids"][4] = 102
        d["rows"][u]["ids"][1] = 103
        d["rows"][v]["ids"][7] = 104
        result = classify(a,b,deepcopy(b),d)
        self.assertEqual(result["counts"], dict(same_as_B=1,back_to_A=1,third_sequence=3,
                         newly_different=1,prefix_same_as_B=2,prefix_same_as_A=2,prefix_neither=1))
        self.assertFalse(result["native_capacity_exact"])
        self.assertTrue(classify(a,b,deepcopy(b),deepcopy(b))["native_capacity_exact"])

    def test_wrong_order_cannot_pass_even_for_exact_ids(self):
        x,y = stream(),stream()
        y["order"].reverse()
        for c,d in ((x,y),(y,x)):
            with self.assertRaises(ValueError):
                classify(x,x,c,d)

    def test_match_ids_alone_insufficient(self):
        x,y = stream(),stream()
        y["rows"][y["order"][0]]["widths"] = [1]*512
        self.assertFalse(classify(x,x,x,y)["native_capacity_exact"])

    def test_round(self):
        for i in [True,0,4,"2"]:
            with self.assertRaises(ValueError):
                observed(i)


if __name__ == "__main__":
    unittest.main()
