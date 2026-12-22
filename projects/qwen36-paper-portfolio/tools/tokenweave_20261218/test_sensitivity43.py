"""Checks for S43. Synthetic clocks are never evidence of acceleration."""
import copy
from hashlib import sha256
import json
import tempfile
from pathlib import Path
import unittest
import sensitivity43 as s


def timeline(serial=False,cost=1.,comm=.5):
    m=c=0.
    z=dict(o=[],main=[],q=[],comm=[])
    def op(key):
        nonlocal m
        z[key].append([m,m+cost])
        m+=cost
    def ar():
        nonlocal m,c
        t=max(m,c)
        z["comm"].append([t,t+comm/2,t+comm])
        c=t+comm
        if serial:
            m=c
    for _ in range(3):
        op("o")
        ar()
    for i in range(3):
        m=max(m,z["comm"][i][-1])
        for _ in range(3):
            op("main")
        ar()
    for i in range(3):
        m=max(m,z["comm"][3+i][-1])
        op("q")
    z["done"]=m+.1
    return z


def case(cost=1.,comm=.5,bonus=0.):
    def values(k):
        p=timeline(k in "DF",cost if k in "DF" else 1.,comm if k in "DF" else .5)
        burst=(p["done"]+.1+(bonus if k in "CE" else 0.))*6
        return dict(wall_ms=burst+.02,burst_ms=burst,timeline=[p]*6 if k in "EF" else [])
    return {k:values(k) for k in "CDEF"}


def worker(n):
    v=case()
    return dict(rows=n,complete=True,samples=[dict(order=s.ORDERS[(i-2)%4],values=v) for i in range(14)])


class Replay(unittest.TestCase):
    def test_idle_communication_not_subtracted(self):
        e=timeline()
        result=s.evaluate(e,timeline(True,comm=.1))
        self.assertAlmostEqual(result["all"],0)
        self.assertAlmostEqual(result["collectives"],0)
        self.assertAlmostEqual(result["optimistic"],0)
        self.assertAlmostEqual(s.one_sample([case()]*4)["serial_extra_device"],3.)

    def test_dependency_changes(self):
        e=timeline()
        for a,b in ((1.2,.5),(.2,2.),(.1,.1),(.8,.3),(.08,1.4)):
            f=timeline(True,a,b)
            saved=s.evaluate(e,f)
            self.assertAlmostEqual(saved["all"],e["done"]-timeline(False,a,b)["done"])
            self.assertAlmostEqual(saved["compute"],e["done"]-timeline(False,a,.5)["done"])
            self.assertAlmostEqual(saved["collectives"],e["done"]-timeline(False,1.,b)["done"])
            self.assertAlmostEqual(saved["optimistic"],e["done"]-timeline(False,min(1.,a),min(.5,b))["done"])

    def test_reselect_rank(self):
        a,b=case(.7,.5,1.),case(1.02,.5)
        result=s.one_sample([a,a,a,b])
        self.assertAlmostEqual(result["all"],.7)
        self.assertAlmostEqual(result["optimistic"],1.)

    def test_negative_and_nonfinite(self):
        for v in (-1, float("nan"),float("inf"),False):
            a=timeline()
            a["o"][1][1]=v
            with self.assertRaises(ValueError):
                s.nodes(a)
        with self.assertRaisesRegex(ValueError,"not serialized"):
            s.evaluate(timeline(),timeline())

    def test_out_of_order(self):
        f=timeline(True)
        for key in ("q","main","o","comm"):
            bad=copy.deepcopy(f)
            bad[key][1][0]=0
            with self.assertRaises(ValueError):
                s.evaluate(timeline(),bad)

    def test_coverage(self):
        rows=[worker(7200) for _ in range(4)]
        self.assertFalse(s.frame(rows)["stable_positive"])
        with self.assertRaises(ValueError):
            s.frame(rows[:3])
        rows[-1]["samples"][-1]["order"]="CDEF"
        with self.assertRaisesRegex(ValueError,"order"):
            s.frame(rows)
        x=case()
        x["E"]["burst_ms"]=1
        with self.assertRaisesRegex(ValueError,"exceed"):
            s.one_sample([x]*4)

    def test_digest_and_binding(self):
        with tempfile.TemporaryDirectory() as d:
            owner=Path(d)
            out=owner/"results"
            out.mkdir()
            (owner/"exit_code").write_text("0")
            def write(path,obj):
                buf=json.dumps(obj).encode()
                path.write_bytes(buf)
                return sha256(buf).hexdigest()
            records=[{}, {}, {}, {}]+[worker(i) for i in (7184,7200,7722,7218)]
            pins=[write(out/f"rank-{i}.json",dict(rank=i,physical=i+2,config={},frames=records))
                  for i in range(4)]
            a=owner/"a"
            pin=write(a,dict(config={},ranks_sha256=pins,exact_chain_checks=4544))
            self.assertFalse(s.run(owner,a,pin)["model_claim"])
            (out/"rank-3.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"digest"):
                s.run(owner,a,pin)
            with self.assertRaisesRegex(ValueError,"digest"):
                s.run(owner,a,"other")
