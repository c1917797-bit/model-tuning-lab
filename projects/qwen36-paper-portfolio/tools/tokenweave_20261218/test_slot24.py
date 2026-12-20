import unittest
import slot24 as s


class SlotTest(unittest.TestCase):
    def sample(self):
        item=dict(key="request-28",start=49280,loc=[[10,20],[0,29]],q=10)
        values={k:"1"*64 for k in s.base.INPUTS}
        ref={k:dict(values) for k in ("A","R")}
        ref["R"]["ba"]="2"*64
        probe={k:{p:dict(ba=v["ba"] if p=="native" else "1"*64)
                  for p in s.variants(20)} for k,v in ref.items()}
        ends={k:dict(data={x:{"sha":h} for x,h in ref[k].items()},q=10,offset=z,total=t)
              for k,(z,t) in zip(ref,item["loc"])}
        return dict(row=item,refs=ref,probe=probe),ends

    def test_rounding(self):
        for i in range(1,8065):
            p=s.variants(i)
            self.assertTrue(i<=p["aligned"]<=p["floor2048"]<=p["fixed"]==8064)
            self.assertEqual(p["aligned"]%128,0)
        for i in (0,-1,8065,True):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                s.variants(i)

    def test_separate(self):
        e,x=self.sample()
        result=s.evaluate(e,x)
        self.assertTrue(result["qualified"])
        p=result["comparisons"]["ba"]
        self.assertTrue(p["native"]["both"] and not p["native"]["stable"])
        self.assertTrue(p["fixed"]["stable"] and not p["fixed"]["both"])
        self.assertTrue(p["fixed"]["both_ref_a"] and not p["fixed"]["both_ref_r"])
        x["R"]["data"]["qkv"]["sha"]="3"*64
        self.assertFalse(s.evaluate(e,x)["qualified"])

    def test_reject(self):
        for what in ("height","probe","rerun","tail","norm"):
            e,x=self.sample()
            if what=="height":
                x["A"]["total"]+=1
            if what=="probe":
                del e["probe"]["R"]["fixed"]
            if what=="rerun":
                e["probe"]["R"]["native"]["ba"]="3"*64
            if what=="tail":
                e["row"]["key"],e["row"]["start"]=s.TARGET
            if what=="norm":
                e["refs"]["R"]["norm_in"]="4"*64
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                s.evaluate(e,x)
