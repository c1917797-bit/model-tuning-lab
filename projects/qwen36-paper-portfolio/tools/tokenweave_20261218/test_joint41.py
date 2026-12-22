"""CPU contract checks only. No live device, plan, or speed claims."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import joint41 as j
import test_chain32 as parent


class Replay(unittest.TestCase):
    setUpClass = classmethod(parent.Replay.setUpClass.__func__)
    prep = parent.Replay.prep

    def setUp(self):
        parent.Replay.setUp(self)
        for key in ("z","parent"):
            p = patch.object(j.base.held,key,getattr(j.base,key))
            p.start()
            self.addCleanup(p.stop)

    def engine(self,mode):
        lib = j.engine(mode)
        sim = lambda width: ("wo","wup","wq") if width==5 else j.select37.weights(width)
        lib.weights = sim
        names = lib.choices("goz",mode)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(),2),names,5)
        table = {str(step):[spec]*4 for step,_,_ in self.geom}
        return lib,lib.configure(self.prev,self.geom,table,names,None)

    def test_schedule_and_placement(self):
        for mode in j.MODES:
            lib,cfg = self.engine(mode)
            self.assertEqual(cfg["pin"],j.identity({k:v for k,v in cfg.items() if k!="pin"}))
            self.assertEqual(cfg["program_sha256"]["C"],cfg["parent_core_sha256"])
            self.assertNotEqual(cfg["program_sha256"]["C"],cfg["program_sha256"]["Z"])
            self.assertEqual(cfg["tail_runs"],24)
            for step,_,n in self.geom:
                cut = cfg["layouts"][str(n)]["Z"]
                k = cut["k"]
                args = self.prep(n)
                info = {}
                check,_ = lib.kernels(cfg,self.geom,step,0,info)
                row = check(*args)
                self.assertEqual(row["full"],{"C":[],"Z":[]})
                self.assertEqual(row["calls"]["C"],j.m.schedule(cut))
                wanted = [k,k,n-2*k]
                actual = row["calls"]["Z"]
                for key,expect in (("wo",[k,n-k]),("wd",wanted),("wq",wanted),
                                   ("ar",wanted*2),("wup",wanted if mode=="o" else [k,n-k])):
                    self.assertEqual([x for op,x in actual if op==key],expect)
                self.assertEqual(info["roundtrips"],3)
                formats=info["formats"]
                self.assertEqual(formats["actual"]["C"],formats["actual"]["Z"])
                self.assertEqual(formats["changes"],[])

    def test_real_layouts(self):
        for mode in j.MODES:
            lib=j.engine(mode)
            names=lib.choices("goz",mode)
            for width,count in ((3584,2),(4096,3)):
                spec=lib.spec(dict.fromkeys(lib.KEYS.values(),2),names,width)
                self.assertEqual(len(spec["packed"]),count)
                for side in ("C","Z"):
                    self.assertEqual(spec["actual"][side]["wd"],2)
                    self.assertEqual(spec["actual"][side]["wq"],29 if width==4096 else 2)
            with self.assertRaises(RuntimeError):
                lib.choices("c",mode)
        with self.assertRaises(RuntimeError):
            j.engine("unknown")

    def test_candidate_only_bit_flip_prevents_bursts(self):
        lib,cfg=self.engine("ou")
        args=self.prep(7184)
        torch_proxy=args[0]
        linear=torch_proxy.nn.functional.linear
        def corrupt(x,w):
            y=linear(x,w)
            if len(x)==7184-2304 and list(w.shape)==self.shapes["wup"]:
                y.view(torch.int16)[0,0]^=1
            return y
        torch_proxy.nn.functional.linear=corrupt
        sess=lib.session(cfg,self.geom,self.geom,0)
        with patch.object(j.m.screen.base,"burst",side_effect=AssertionError):
            row=sess.execute(*args)
        self.assertFalse(row.get("complete"))
        self.assertEqual(row["full"]["C"],[])
        self.assertIn("up",row["full"]["Z"])
        self.assertEqual(sess.passed,0)
        self.assertEqual(list(sess),self.geom)

    def test_timing_and_review(self):
        lib,cfg=self.engine("ou")
        frames=[dict(step=s,rows=n,layer=l) for s,l,n in self.geom]
        sess=lib.session(cfg,frames,self.geom,0)
        data=[]
        for frame in sess:
            rec=sess.execute(*self.prep(frame["rows"]))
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
                    doc=dict(rank=rank,physical=rank+2,config=cfg,frames=deepcopy(data))
                    for row in doc["frames"]:
                        row["chain32"].update(rank=rank,physical=rank+2)
                    (out/f"rank-{rank}.json").write_text(json.dumps(doc))
                with patch.object(lib.runner.tw_inputs,"private"):
                    return lib.review(out,cfg)
            summary=read()
            self.assertEqual(summary["exact_chain_checks"],2272)
            self.assertEqual(summary["comparison"],"goz_ou_vs_goz")
            self.assertFalse(summary["formal"] or summary["q64_measured"])
            data[0]["calls"]["Z"][2][1]+=1
            with self.assertRaisesRegex(RuntimeError,"preflight"):
                read()


if __name__=="__main__":
    unittest.main()
