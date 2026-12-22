"""Adversarial checks on span identity, critical-rank changes and acceptance."""
from copy import deepcopy
import unittest

import pair36 as q


class TestPair(unittest.TestCase):
    def fixture(self,mode):
        v=q.v
        plan=v.choose([7200]*272)
        obs=v.sha(v.render(v.p.blob(v.HERE/"tw_observe.py"),mode,plan))
        ref=dict(reference="native",variant=mode,observer=obs,
                 sample_heights={k:[list(t) for t in sorted(f.items())] for k,f in plan.items()})
        samples=[]
        for i,n in plan["timed"].items():
            per_rank=([61,60,62,64] if mode=="C" else [60,62,60,61])
            clocks=[[j*x for j in range(16)] for x in per_rank]
            samples.append(dict(step=i+512,index=i,n=n,layout="shared"+str(i),
                                **q.span.summarize(clocks)))
        return dict(owner=mode+"-instance",mode=mode,prior="validated",binding=ref,length=65536,
                    ordered_api_only=True,diagnostic_only=True,formal=False,formal_performance=False,
                    free_admission=False,gates=dict(full_layout=True),replay_exact=True,
                    same_input_ok=True,alignment=dict(http=dict(measured_exact=32,warm_exact=2)),
                    span=dict(layout="full",checks=720,failures=[],anchors=list(q.span.LAYERS),
                              files=[mode+str(i) for i in range(4)],num_eligible=272,
                              samples=samples,source=obs,max_live_delta=10))

    def test_slow_rank_recomputed(self):
        c,z=self.fixture("C"),self.fixture("Z")
        v=q.pair(c,z)
        self.assertEqual(v["wins"],8)
        self.assertEqual(v["mean_saved_ms"],30)
        self.assertEqual(v["rows"][0]["physical"],[5,3])
        self.assertTrue(v["time_screen"])
        self.assertFalse(any(v[k] for k in ("formal","throughput_claim","full_state_credit",
                                             "allocator_peak_proven")))

    def test_reject_broken_records(self):
        c,z=self.fixture("C"),self.fixture("Z")
        for path,value in [(("replay_exact",),False),(("span","failures"),[13]),
                           (("span","layout"),"other"),(("span","source"),"f"*64),
                           (("span","samples",2,"max_ms"),1),(("alignment","http","measured_exact"),31),
                           (("binding","reference"),"another")]:
            with self.subTest(path=path):
                bad=deepcopy(z)
                parent=bad
                for item in path[:-1]:
                    parent=parent[item]
                parent[path[-1]]=value
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    q.pair(c,bad)

    def test_scattered_first_occurrences(self):
        c,z=self.fixture("C"),self.fixture("Z")
        timed={idx:n for idx,n in zip(q.v.TARGETS,[7170,7178,7184,7188,7312,7188,7188,7188])}
        proof={1:7170,37:7178,64:7184,83:7188,72:7312}
        plan=dict(timed=timed,control=proof)
        for doc in (c,z):
            b=doc["binding"]
            b["sample_heights"]={k:[list(t) for t in sorted(f.items())] for k,f in plan.items()}
            obs=q.v.sha(q.v.render(q.v.p.blob(q.v.HERE/"tw_observe.py"),doc["mode"],plan))
            b["observer"]=doc["span"]["source"]=obs
            doc["span"]["checks"]=720*len(proof)
            for x in doc["span"]["samples"]:
                x["n"]=timed[x["index"]]
        self.assertTrue(q.pair(c,z)["time_screen"])

    def test_no_outlier_credit(self):
        rows=[dict(c_ms=1000,z_ms=999) for _ in range(8)]
        rows[0]["z_ms"]=10
        result=q.screen(rows)
        self.assertGreater(result["mean_saved_ms"],q.MIN_MS)
        self.assertFalse(result["time_screen"])


if __name__=="__main__":
    unittest.main()
