"""CPU contract tests only. No timing or memory claims."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import side68 as s
import test_joint41 as fixture


class TestSide68(unittest.TestCase):
    setUpClass = classmethod(fixture.Replay.setUpClass.__func__)
    setUp = fixture.Replay.setUp
    prep = fixture.Replay.prep

    def engine(self):
        lib = s.engine()
        lib.weights = lambda width: ("wo", "wup", "wq") if width == 5 else s.j.select37.weights(width)
        names = lib.choices("goz", s.MODE)
        spec = lib.spec(dict.fromkeys(lib.KEYS.values(), 2), names, 5)
        table = {str(step): [spec]*4 for step, _, _ in self.geom}
        return lib, lib.configure(self.prev, self.geom, table, names, None)

    def test_limits(self):
        for fault in ("none","rejected","unbound","leak"):
            main,ctrl,free = object(),object(),object()
            class API:
                caps = {}
                def Stream(self):
                    return free
                def get_stream_limit(self, stream):
                    return dict(cube_core_num=20,vector_core_num=self.caps.get(stream,40))
                def set_stream_limit(self, stream, vector_num):
                    if fault=="rejected":
                        raise RuntimeError("unsupported")
                    self.caps[stream]=vector_num
                def synchronize(self):
                    pass
                def reset_stream_limit(self,stream):
                    if fault!="leak":
                        self.caps.pop(stream,None)
            api=API()
            def invoke(stream,used):
                self.assertIs(stream,free)
                if fault!="unbound":
                    used.extend(["C","Z"])
                return 1
            if fault=="none":
                val,proof=s.budget(api,main,ctrl,invoke)
                self.assertEqual(val,1)
                self.assertEqual(proof["after"],[[20,40],[20,40],[20,12]])
                proof["after"][1][1]=12
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    s.validate(proof)
            else:
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    s.budget(api,main,ctrl,invoke)
            if fault!="leak":
                self.assertFalse(api.caps)

    def test_chain(self):
        lib, cfg = self.engine()
        self.assertEqual(cfg["stage"],"side68")
        self.assertEqual(cfg["pin"],s.j.identity({k:v for k,v in cfg.items() if k != "pin"}))
        for step,_,n in self.geom:
            info={}
            pre, _ = lib.kernels(cfg,self.geom,step,0,info)
            t,dist,d,stream,norm = self.prep(n)
            def same_stream(api,main,control,invoke):
                used=[]
                val=invoke(control,used)
                self.assertEqual(used,["C","Z"])
                return val,dict(test=True)
            with patch.object(s,"budget",same_stream):
                row=pre(t,dist,d,stream,norm)
            self.assertEqual(row["full"],{"C":[],"Z":[]})
            self.assertEqual(row["calls"]["C"],row["calls"]["Z"])
            self.assertEqual(sum(name=="ar" for name,n in row["calls"]["Z"]),6)
            self.assertEqual(info["stream68"],dict(test=True))
