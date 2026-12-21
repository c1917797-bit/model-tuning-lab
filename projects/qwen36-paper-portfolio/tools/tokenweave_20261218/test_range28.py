"""Offline audit and bit tests for the deployment shape screen. No devices."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

HERE=Path(__file__).resolve().parent


@contextmanager
def subject():
    name="shape_screen28"
    spec=importlib.util.spec_from_file_location(name,HERE/"range28.py")
    m=importlib.util.module_from_spec(spec)
    with patch.object(sys,"path",list(sys.path)),patch.dict(os.environ,Q38_TW_LIB=str(HERE)):
        spec.loader.exec_module(m)
        yield m


class Cases(unittest.TestCase):
    def test_strict_bits(self):
        with subject() as m:
            a=torch.tensor([1,0,2],dtype=torch.bfloat16)
            b=torch.tensor([1,-0.,3],dtype=torch.bfloat16)
            self.assertEqual(m.compare(torch,a,a),[0,-1])
            self.assertEqual(m.compare(torch,a,b),[2,1])
            with self.assertRaises(RuntimeError):
                m.compare(torch,a,b.float())

    def test_provenance(self):
        with subject() as m,tempfile.TemporaryDirectory() as d:
            root=Path(d)
            out=root/"results"
            out.mkdir()
            (root/"exit_code").write_text("0")
            frames=[dict(step=i,rows=7168+i) for i in range(4)]
            cfg=dict(pin="x",inputs=dict(frames=frames))
            data=[dict(rows=[[h,[0,-1],[0,-1],[0,-1]] for h in m.HEIGHTS+(f["rows"],)],
                       switched=[[0,-1]]*3,original_full_exact=True) for f in frames]
            def report(i):
                path=out/f"rank-{i}.json"
                path.write_text(json.dumps(dict(rank=i,physical=i+2,config=cfg,frames=data)))
            with patch.object(m,"plan",return_value=cfg),patch.object(m.ti,"private"):
                for i in range(4):
                    report(i)
                good=m.audit(root,out,"x")
                self.assertTrue(good["all_exact"])
                self.assertEqual(good["checks"],3888)
                data[1]["rows"][1][1]=[1,0]
                report(2)
                bad=m.audit(root,out,"x")
                self.assertFalse(bad["all_exact"])
                self.assertEqual(bad["failures"],[[1,2,2,"up",1,0]])
                data[1]["rows"].pop(0)
                report(2)
                with self.assertRaises(RuntimeError):
                    m.audit(root,out,"x")
