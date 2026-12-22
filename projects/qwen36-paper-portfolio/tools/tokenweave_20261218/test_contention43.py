"""CPU-only TP4 event and audit controls. No performance estimates."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import contention43 as c
import test_chain32 as parent


class Replay(unittest.TestCase):
    setUpClass=classmethod(parent.Replay.setUpClass.__func__)
    prep=parent.Replay.prep

    def setUp(self):
        parent.Replay.setUp(self)
        for key in ("z","parent"):
            p=patch.object(c.base.held,key,getattr(c.base,key))
            p.start()
            self.addCleanup(p.stop)
        self.lib=c.engine()
        self.lib.weights=lambda n: ("wo","wup","wq") if n==5 else c.select37.weights(n)
        spec=self.lib.spec(dict.fromkeys(self.lib.KEYS.values(),2),c.POLICIES,5)
        self.table={str(step):[spec]*4 for step,_,_ in self.geom}
        self.cfg=self.lib.configure(self.prev,self.geom,self.table,c.POLICIES,None)

    def test_control_and_serial(self):
        self.assertEqual(self.cfg["arms"],list("CDEF"))
        self.assertEqual(self.cfg["variants"]["C"],self.cfg["parent_core_sha256"])
        self.assertNotEqual(self.cfg["variants"]["C"],self.cfg["variants"]["D"])
        self.assertEqual(self.cfg["pin"],c.identity({k:v for k,v in self.cfg.items() if k!="pin"}))
        for a,b in c.o.PAIRS:
            self.assertEqual(sum(row.index(a)<row.index(b) for row in self.cfg["order"][2:]),6)
        for s,_,n in self.geom:
            info={}
            check,_=self.lib.kernels(self.cfg,self.geom,s,0,info)
            rec=check(*self.prep(n))
            self.assertTrue(rec["complete"])
            self.assertEqual(rec["full"],{a:[] for a in c.o.ARMS})
            self.assertEqual(info["formats"]["actual"]["C"],info["formats"]["actual"]["D"])
            self.assertEqual(info["roundtrips"],3)
            for a in c.o.ARMS:
                self.assertEqual(rec["calls"][a],c.m.schedule(self.cfg["layouts"][str(n)]))

    def test_incorrect_numeric_never_timed(self):
        session=self.lib.session(self.cfg,self.geom,self.geom,0)
        args=self.prep(7184)
        args[2]["up"].view(torch.int16)[0,1]^=1
        with patch.object(c.m.screen.base,"burst",side_effect=AssertionError):
            rec=session.execute(*args)
        self.assertFalse(rec.get("complete"))
        self.assertEqual(rec["full"],{"C":["up"]})
        self.assertEqual(session.passed,0)
        self.assertEqual(list(session),self.geom)

    def test_pair_and_clock(self):
        _,measure=self.lib.kernels(self.cfg,self.geom,17,0,{})
        rec=measure(*self.prep(7184))
        self.assertEqual(len(rec["samples"]),14)
        vals=rec["samples"][2]["values"]
        self.assertGreater(vals["D"]["burst_ms"],vals["C"]["burst_ms"])
        for arm in "CD":
            self.assertEqual(vals[arm]["timeline"],[])
        for arm in "EF":
            self.assertEqual(len(vals[arm]["timeline"]),6)
            for row in vals[arm]["timeline"]:
                c.validate(row,arm)
                self.assertEqual(len(row["extra"]),6 if arm=="F" else 0)
                self.assertEqual(row["done"],vals[arm]["burst_ms"]/6)
                self.assertEqual([b-a for a,b in row["q"]+row["o"]],[3]*6)
                self.assertEqual([b-a for a,b,_ in row["comm"]],[4]*6)
                self.assertEqual(sum(c.o.intersection(row["o"][1],x) for x in row["comm"]),
                                 3 if arm=="E" else 0)
        wrong=deepcopy(vals["F"]["timeline"][0])
        wrong["extra"][0][1]=wrong["extra"][0][0]
        with self.assertRaises(RuntimeError):
            c.validate(wrong,"F")

    def test_audit_and_rejections(self):
        frames=[dict(step=s,rows=n,layer=l) for s,l,n in self.geom]
        session=self.lib.session(self.cfg,frames,self.geom,0)
        data=[]
        for frame in session:
            rec=session.execute(*self.prep(frame["rows"]))
            self.assertTrue(rec["complete"])
            data.append(dict(rec,**frame))
        self.assertEqual(len(data),8)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            def read():
                for rank in range(4):
                    doc=dict(rank=rank,physical=rank+2,config=self.cfg,frames=deepcopy(data))
                    for row in doc["frames"]:
                        row["chain32"].update(rank=rank,physical=rank+2)
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(self.lib.runner.tw_inputs,"private"):
                    return c.review(out,self.cfg)
            result=read()
            self.assertEqual(result["exact_chain_checks"],4544)
            self.assertFalse(result["formal"] or result["model_claim"])
            self.assertEqual(len(result["ranks_sha256"]),4)
            data[-1]["chain32"]["roundtrips"]=2
            with self.assertRaisesRegex(RuntimeError,"layout"):
                read()
            data[-1]["chain32"]["roundtrips"]=3
            data[-1]["samples"][12]["values"]["F"]["timeline"][3]["extra"].pop()
            with self.assertRaisesRegex(RuntimeError,"wait or edge"):
                read()


if __name__=="__main__":
    unittest.main()
