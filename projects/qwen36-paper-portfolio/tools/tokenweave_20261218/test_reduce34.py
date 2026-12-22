"""Synthetic CPU controls for the frozen Q64 intervention and its adjudication.

A native counterexample is a successful reproduction of a *difference*.
These fixtures never qualify HCCL, a model or the free-schedule contract.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import record34 as record
import reduce34 as r


def h(label):
    return record.digest(label.encode())


PIN = h("plan")
KEYS = [f"request-{i:02}" for i in range(32)]
INPUT = [h(f"input-{i}") for i in range(4)]
LOCAL = [h(f"local-{i}") for i in range(4)]
FOCUS = {"A":[7176,3592],"R":[7180,5388],"C":[2304,1731],
         "Ar":[7176,5388],"Ra":[7180,3592],"Al":[7176,3588],
         "Rl":[7180,3588],"Ah":[7176,5384],"Rh":[7180,5384]}


def sample():
    rows = []
    docs = [[dict(rank=i,physical=i+2,pin=PIN,hccl="true",pid=100+i,
                  torch="cpu",torch_npu="test",stack=["0.30.0","0.30.0"])]
            for i in range(4)]
    for j,key in enumerate(KEYS):
        # Reconstruct the same four local vectors across different placements.
        a = h("first")
        b = a if j>=27 else h("second")
        reduced = dict(A=a,R=b,C=b)
        obs = {}
        for tag,(length,local) in list(FOCUS.items())[:3]:
            if j>=27 and tag=="A":
                # The five equal controls use R's physical layout for A too.
                length,local = FOCUS["R"]
            total,row = (7180,5388) if tag=="C" else (length,local)
            loc = dict(length=length,local=local,total=total,row=row,start=0,
                       split=tag=="C",q=total-row)
            obs[tag] = dict(loc=loc,inputs=INPUT.copy(),local_sums=LOCAL.copy(),
                            reduced=reduced[tag])
        rows.append(dict(key=key,observations=obs))
        delta = dict(A_R=9 if j<27 else 0,R_C=0)
        if key=="request-13":
            reduced.update(Ar=b,Ra=a,Al=a,Rl=h("fifth"),Ah=b,Rh=h("eighth"))
            delta.update(A_Ar=9,R_Ra=9,A_Ra=0,R_Ar=0,Al_Rl=3,Ah_Rh=4)
        for i,doc in enumerate(docs):
            doc.append(dict(key=key,x=INPUT[i],y=LOCAL[i],delta=dict(delta),
                            sums={k:[v,v] for k,v in reduced.items()}))
    return rows,docs


class Receipts(unittest.TestCase):
    def setUp(self):
        self.rows,self.docs = sample()

    def judge(self):
        return r.judge(self.rows,self.docs,PIN)

    def test_native_counterexample_is_not_admission(self):
        out = self.judge()
        self.assertEqual(out["checks"],dict(input=128,local=128,repeat=408,replicas=306,
                                            A=128,R=128,C=128,pair=32))
        self.assertTrue(out["all_exact"])
        self.assertEqual(out["failures"],[])
        self.assertEqual((out["changed"],out["unique_local"]),(27,1))
        self.assertEqual(out["focus"],dict(A_R=9,R_C=0,A_Ar=9,R_Ra=9,A_Ra=0,
                                           R_Ar=0,Al_Rl=3,Ah_Rh=4))
        for flag in ("formal","accuracy","model_acceptance"):
            self.assertIs(out[flag],False)

    def test_all_historical_inputs_and_locals_are_required(self):
        for k in ("A","R","C"):
            for name,reason in (("inputs","input"),("local_sums","local")):
                for rank in (0,3):
                    rows = deepcopy(self.rows)
                    rows[17]["observations"][k][name][rank] = h("stale")
                    out = r.judge(rows,self.docs,PIN)
                    self.assertFalse(out["all_exact"])
                    self.assertEqual(out["failures"],[["request-17",reason]])
                    self.assertEqual(out["checks"][reason],127)

    def test_observed_row_identity_and_reduced_endpoints(self):
        self.docs[2][1]["x"] = h("other input")
        self.docs[3][31]["y"] = h("other product")
        self.rows[13]["observations"]["A"]["reduced"] = h("second")
        out = self.judge()
        self.assertFalse(out["all_exact"])
        self.assertCountEqual(out["failures"],[["request-00","input"],["request-30","local"],
                              ["request-13","pair"]]+[["request-13","A"]]*4)
        self.assertEqual(out["checks"]["pair"],31)

    def test_mismatch_and_reverse_coverage(self):
        self.docs[1][14]["sums"]["Al"][1] = h("drift")
        out = self.judge()
        self.assertFalse(out["all_exact"])
        self.assertEqual(out["failures"],[["request-13","repeat"],["request-13","replicas"]])
        self.docs[1][14]["sums"]["Al"].pop()
        with self.assertRaisesRegex(ValueError,"digest"):
            self.judge()

    def test_missing_rank_row_or_position(self):
        for rank in range(4):
            with self.assertRaisesRegex(ValueError,"incomplete sample"):
                r.judge(self.rows,self.docs[:rank]+self.docs[rank+1:],PIN)
        with self.assertRaisesRegex(ValueError,"incomplete sample"):
            r.judge(self.rows[:-1],self.docs,PIN)
        self.docs[3][14]["sums"].pop("Ah")
        with self.assertRaisesRegex(ValueError,"geometry"):
            self.judge()
        self.docs[3].pop()
        with self.assertRaisesRegex(ValueError,"rank"):
            self.judge()

    def test_rank_scope_and_wrong_id(self):
        for field,value in (("rank",0),("physical",5),("pin",h("stale")),("pid",100),
                            ("hccl","false"),("stack",["0.30.0","0.23.0"])):
            docs = deepcopy(self.docs)
            docs[1][0][field] = value
            with self.assertRaises(ValueError):
                r.judge(self.rows,docs,PIN)
        self.docs[1][14]["key"] = "request-14"
        with self.assertRaisesRegex(ValueError,"geometry"):
            self.judge()

    def test_wrong_count_or_missing_contrast(self):
        self.docs[3][14]["delta"]["A_R"] += 1
        with self.assertRaisesRegex(ValueError,"rank count mismatch"):
            self.judge()
        for value in (0,-1,5121,True,9.0):
            for d in self.docs:
                d[14]["delta"]["A_R"] = value
            with self.assertRaisesRegex(ValueError,"word count"):
                self.judge()
        for d in self.docs:
            d[14]["delta"]["A_R"] = 9
            d[14]["delta"]["R_C"] = 2
        with self.assertRaisesRegex(ValueError,"word count"):
            self.judge()
        for d in self.docs:
            d[14]["delta"].pop("Al_Rl")
        with self.assertRaisesRegex(ValueError,"missing contrasts"):
            self.judge()

    def test_placements(self):
        self.assertEqual(r.placements(self.rows[13]),FOCUS)
        self.rows[13]["observations"]["R"]["loc"]["local"] += 1
        with self.assertRaisesRegex(ValueError,"focus geometry"):
            self.judge()
        self.rows[10]["observations"]["R"]["loc"]["local"] = 7180
        with self.assertRaisesRegex(ValueError,"invalid placement"):
            self.judge()


class Inputs(unittest.TestCase):
    def test_prompt_count_ids_and_hash(self):
        with TemporaryDirectory() as work:
            f = Path(work)/"request.json"
            ids = [42]*65536
            f.write_bytes(json.dumps(dict(prompt=ids)).encode())
            self.assertEqual(record.payload(f),(r.sha(f),ids))
            for invalid in (ids[:-1],ids+[1],ids[:-1]+[True],ids[:-1]+[-1]):
                f.write_bytes(json.dumps(dict(prompt=invalid)).encode())
                with self.assertRaisesRegex(ValueError,"prompt"):
                    record.payload(f)

    def test_plan_rejects_missing_or_invented_id(self):
        with TemporaryDirectory() as work:
            f = Path(work)/"archive.json"
            for bad in ("request-14","request-32"):
                rows,_ = sample()
                rows[13]["key"] = bad
                f.write_bytes(json.dumps(dict(rows=rows)).encode())
                with patch.object(r,"ARCHIVE",r.sha(f)),self.assertRaisesRegex(ValueError,"request coverage"):
                    r.plan(f)

    def test_history_freeze_uses_independent_references(self):
        rows,_ = sample()
        with TemporaryDirectory() as work:
            root = Path(work)
            d = root/"test"
            here = d/"tw19wd"
            here.mkdir(parents=True)
            (here/"tw27-witness.json").write_text('{"replay_exact":true}',encoding="ascii")
            for tag in "arc":
                (root/f"tw27-{tag}64.test").mkdir()
            def arm(k):
                return ((None,None,{(v["key"],0):v["observations"][k] for v in rows}),)
            def contrast(a,b):
                same = a["inputs"]==b["inputs"]
                local = a["local_sums"]==b["local_sums"]
                equal = same and local and a["reduced"]==b["reduced"]
                return dict(same_input=same,same_local=local,first_observed="equal" if equal else "changed")
            boundary = NS(__file__=str(here/"boundary32.py"),PINS={},p=NS(contrast=contrast),
                          z=NS(HERE=here,digest=lambda f:record.BOUNDARY,setup=lambda *a:(None,None),
                               inspect=lambda *a:arm("A")),
                          n=NS(prepare=lambda *a:(None,arm("C")),inspect=lambda *a:arm("R"),
                               compare=lambda *a:None),
                          w=NS(KEYS=KEYS,g=NS(geometry=lambda a:None),compare=lambda *a:dict(replay_exact=True)))
            with patch.dict(sys.modules,{"boundary32":boundary}),patch.object(record,"HERE",here), \
                 patch.object(record,"payload",return_value=(h("request"),[1,2,3])):
                self.assertEqual(len(record.freeze(d)["rows"]),32)
                for k,field in (("A","inputs"),("R","local_sums"),("C","inputs"),("C","local_sums")):
                    v = rows[11]["observations"][k][field]
                    old,v[1] = v[1],h("stale")
                    with self.assertRaisesRegex(ValueError,"before-value"):
                        record.freeze(d)
                    v[1] = old
                rows[0]["observations"]["A"]["reduced"] = h("second")
                with self.assertRaisesRegex(ValueError,"historical coverage"):
                    record.freeze(d)


class Order(unittest.TestCase):
    def test_replay_executes_reverse_and_counts_bf16_words(self):
        import torch as t
        points = {"A":[3,1],"C":[4,2],"R":[5,3]}
        seen = []
        local = t.ones(5120,dtype=t.bfloat16)
        def reduce(mat):
            n = len(mat)
            row = n-2
            seen.append([n,row])
            self.assertTrue(mat.is_contiguous() and t.equal(mat[row],local))
            self.assertFalse(mat[:row].any() or mat[row+1:].any())
            # Equal R/C, exactly two different words from A, one signed zero.
            mat[row,0] = 0.0 if n==3 else -0.0
            mat[row,1] = 1.0 if n==3 else 2.0
        out = r.replay(t,NS(all_reduce=reduce),local,points)
        order = list(points.values())
        self.assertEqual(seen,order+order[::-1])
        self.assertEqual(out["delta"],dict(A_R=2,R_C=0))
        self.assertTrue(all(len(v)==2 and v[0]==v[1] for v in out["sums"].values()))
        self.assertTrue(t.equal(local,t.ones_like(local)))
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            r.vector(t,local.fill_(float("nan")),5120)
        with self.assertRaisesRegex(ValueError,"BF16 ABI"):
            r.vector(t,local.float(),5120)


if __name__=="__main__":
    unittest.main()
