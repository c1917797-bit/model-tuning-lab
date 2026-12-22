"""Host-side guards for four-way latency and exactness receipts."""
import unittest
import cost34 as m


def fake():
    def event(i):
        def stats(ms):
            return dict(wall=ms,device=ms,extra=100,diff=[0]*8)
        return dict(index=i,order=m.order(i),samples=dict(A=stats(2),B=stats(1)))
    def doc(rank):
        return dict(pid=20+rank,rank=rank,physical=rank+2,pin="abcdef",torch="t",
                    torch_npu=m.r.NPU,backend="hccl",env={},frames=[
                        dict(step=s,pairs=[event(i) for i in range(-2,12)]) for s in m.STEPS])
    return [doc(i) for i in range(4)]


class TestCost(unittest.TestCase):
    def result(self,docs):
        return m.inspect({"pin":"abcdef","env":{}},docs)

    def test_accounting(self):
        r=self.result(fake())
        self.assertEqual((r["checks"],r["measured_pairs"]),(3584,48))
        self.assertTrue(r["eligible_for_chain"])
        self.assertFalse(r["formal"])

    def test_wrong_residual_even_during_warmup(self):
        d=fake()
        d[1]["frames"][2]["pairs"][0]["samples"]["B"]["diff"][7]=1
        r=self.result(d)
        self.assertEqual(r["mismatched_words"],1)
        self.assertFalse(r["eligible_for_chain"])

    def test_truncation_or_permutation(self):
        for what in ("labels","missing","card"):
            d=fake()
            sample=d[0]["frames"][1]["pairs"]
            if what=="labels":
                sample[3]["order"]="AB"
            elif what=="missing":
                sample.pop()
            else:
                d[1]["physical"]=2
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                self.result(d)

    def test_slowest_rank_not_mean(self):
        d=fake()
        for item in d[2]["frames"][3]["pairs"][2:]:
            item["samples"]["B"]["wall"]=3
        r=self.result(d)
        self.assertEqual(r["rows"][3]["wall"]["saved"],-1)
        self.assertTrue(r["rows"][3]["device"]["keep"])
        self.assertFalse(r["eligible_for_chain"])

    def test_reject_memory_growth(self):
        d=fake()
        d[2]["frames"][2]["pairs"][9]["samples"]["B"]["extra"]=101
        self.assertFalse(self.result(d)["eligible_for_chain"])

    def test_reject_nan(self):
        d=fake()
        d[3]["frames"][0]["pairs"][8]["samples"]["B"]["device"]=float("nan")
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            self.result(d)


if __name__=="__main__":
    unittest.main()
