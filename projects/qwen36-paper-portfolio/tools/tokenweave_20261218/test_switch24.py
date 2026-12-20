"""Receipt and boundary tests without torch or hardware."""
from pathlib import Path
import unittest
from types import SimpleNamespace
import cause24 as base
import switch24 as sw
import native24


def need(v,why):
    if not v:
        raise ValueError(why)


def index(layout,prefills,slot,starts):
    env=dict(_Watch24=SimpleNamespace(fla=None),_need23=need)
    path=Path(__file__).with_name("isolate24_fx.py")
    exec(compile(path.read_bytes(),str(path),"exec"),env)
    return env["_index24"](layout,prefills,slot,starts)


class Offsets(unittest.TestCase):
    def test_extra_single_decode_row(self):
        layout=[["t",67000,2],["d",65620,1],["p",7168,7168]]
        self.assertEqual(index(layout,[2],2,[0,1,7169]),(1,slice(1,7169)))
        self.assertEqual(index(layout,[2],2,[0,7168]),(0,slice(0,7168)))
        for bad in ([0,1,7168],[0,2,7170],[0,1,2,7170],[5,7173]):
            with self.assertRaises(ValueError):
                index(layout,[2],2,bad)

    def test_width_position_separate(self):
        opts=base.interventions([(20,7188),(896,8064)])
        self.assertEqual(opts["posA"],(20,8064))
        self.assertEqual(opts["posR"],(896,8064))
        self.assertEqual(opts["widthA"],(0,7188))
        self.assertEqual(opts["widthR"],(0,8064))

    def test_no_relabelling(self):
        with self.assertRaises(ValueError):
            native24.native_first(dict(role="Aobs"),dict(role="Bobs"))


class Witness(unittest.TestCase):
    def example(self):
        x={k:k for k in (*base.INPUTS,*base.DOWN,"initial","fla_out","final")}
        y=dict(x,ba="r",a="a2",g="g2",fla_out="out2",final="end2")
        def trace(v):
            return {("k",0):dict(q=64,offset=0,data={k:dict(sha=s) for k,s in v.items()})}
        def subset(v):
            return {k:v[k] for k in ("initial","fla_out","g","beta","final")}
        record=dict(row=dict(key="k",start=0,q=64,loc=[[0,64],[0,128]]),
                    project=dict(A=x,R=y),switch=dict(AA=subset(x),AR=subset(y),RR=subset(y)),
                    ba=dict(A="ba",R="r",solo="ba",posA="r",posR="r",widthA="ba",widthR="r"),
                    stable=dict(native=dict(A="ba",R="r",solo="ba"),
                                methods=dict(pad128=dict(sha256=dict(A="ba",R="ba",solo="ba")))),
                    changes={k:dict(values=n) for k,n in zip(
                      ("observed","offset_only","width_only","solo_vs_A","solo_vs_R"),[1,0,1,0,1])})
        return record,[trace(x),trace(y)]

    def test_ba_only_and_distinct_originals(self):
        r,traces=self.example()
        x=sw.explain(r,traces)
        self.assertTrue(x["sufficient"])
        self.assertTrue(x["stability"]["pad128"]["invariant"])
        self.assertFalse(x["stability"]["pad128"]["both"])
        for name in ("b","q","initial","final"):
            r,traces=self.example()
            traces[1]["k",0]["data"][name]["sha"]="drift"
            self.assertFalse(sw.explain(r,traces)["sufficient"])

    def test_carry_and_bad_reference(self):
        r,traces=self.example()
        traces[1]["k",0]["data"]["initial"]["sha"]="changed"
        r["switch"]["RR"]["initial"]="changed"
        self.assertFalse(sw.explain(r,traces)["sufficient"])
        r["stable"]["native"]["solo"]="bad"
        with self.assertRaises(ValueError):
            sw.explain(r,traces)


if __name__=="__main__":
    unittest.main()
