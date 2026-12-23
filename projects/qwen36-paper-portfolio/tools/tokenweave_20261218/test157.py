from copy import deepcopy
import unittest
import score157 as s


def runs(gains):
    def one(i,arm,wall):
        label=f"test-{arm}-{i}"
        return dict(round=i,owner=label,receipt=label+"-receipt",diagnostic=False,eligible=True,
            profile=32,arm=arm,protocol="test",base_env="test",inputs="test",argv="test",
            output_tokens=16384,wheel=s.WHEELS[32] if arm=="B" else None,
            metrics=dict(wall_ns=wall,output_tok_s=s.TOTAL*1e9/wall,
                         ttft_ms=10,tpot_ms=1,e2e_ms=521))
    return [(one(i,"A",1000000000+g),one(i,"B",1000000000)) for i,g in enumerate(gains,1)]


class Recheck(unittest.TestCase):
    def test_exact_wall_median(self):
        for gain,expected in [(99999999,False),(100000000,True),(100000001,True)]:
            p=s.three(runs([200000000,gain,-10000000]))
            self.assertIs(p["throughput_threshold"],expected)
            self.assertFalse(p["lossless"])

    def test_duplicate_or_changed_conditions(self):
        pairs=runs([1,2,3])
        for bad in (pairs[:1],pairs[:2],pairs[:1]*3,list(reversed(pairs))):
            with self.assertRaises(ValueError):
                s.three(bad)
        for k,v in (("diagnostic",True),("eligible",False),("protocol","other"),("inputs","other"),
                    ("arm","B"),("argv","other"),("receipt",pairs[0][1]["receipt"]),
                    ("owner",pairs[0][0]["owner"]),("base_env","other"),("output_tokens",16383),
                    ("profile",64),("wheel",s.WHEELS[32])):
            p=deepcopy(pairs)
            p[1][0][k]=v
            with self.subTest(field=k),self.assertRaises(ValueError):
                s.three(p)

    def test_common_release_and_slowest_request(self):
        rows=[dict(response_id=i,submit_ns=3*i,done_ns=3*i+2,ttft_ns=1,tpot_ns=1)
              for i in range(2)]
        rows+=[dict(response_id=i+2,submit_ns=12+i,done_ns=200+i,
                    ttft_ns=1+i,tpot_ns=1) for i in range(32)]
        info=s.metrics(rows,9)
        self.assertEqual(info["wall_ns"],222)
        self.assertAlmostEqual(info["p95"]["ttft_ms"],31/1e6)
        for release in (4,13):
            with self.assertRaises(ValueError):
                s.metrics(rows,release)
        rows[-1]["submit_ns"]=201
        with self.assertRaises(ValueError):
            s.metrics(rows,9)

    def test_current_three_piece_gate(self):
        pins={x:x for x in s.release.MODULES}
        head=dict(rank=0,physical=2,pid=42,verify=False,source="tw_live.py",
                  core="tw_lean.py",reference="tw_stream.py",capture="tw_capture.py")
        hit=dict(step=1,n=7170,k=2304,calls=63)
        s.projection(head,hit,pins,0,42,7170)
        for h,x in ((dict(head,core="tw_stream.py"),hit),(head,dict(hit,checks=189)),
                    (head,dict(hit,k=3600)),(dict(head,verify=True),hit)):
            with self.assertRaises(ValueError):
                s.projection(h,x,pins,0,42,7170)
