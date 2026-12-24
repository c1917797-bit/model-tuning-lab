from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
import unittest
from zipfile import ZipFile
from shutil import copyfile

import deploy183 as d
import run162
from test157 import runs


class Unified(unittest.TestCase):
    def test_release_real_payload(self):
        with TemporaryDirectory() as temp:
            top=Path(temp).resolve()
            t=NS(d=top,h=NS(BASE="ascend"),env={"VLLM_PLUGINS":"ascend"},k=64,unified=True)
            folder=d.site(t)
            folder.mkdir(parents=True)
            w=d.wheel(t)
            src=Path(__file__).resolve().parents[2]/"plugin/q38_weave/wheels"/w.name
            copyfile(src,w)
            self.assertEqual(d.digest(w),d.WHEEL)
            with ZipFile(w) as z:
                for name in z.namelist():
                    if name.endswith((".py","METADATA","entry_points.txt")):
                        z.extract(name,folder)
            self.assertEqual(len(d.files(t)),9)
            root=top/"candidate"
            (root/"q38_weave").mkdir(parents=True)
            env=dict(t.env,**d.overlay(t,root))
            self.assertEqual(d.verify_stage(t,root,"B",env),9)
            with self.assertRaises(ValueError):
                d.verify_stage(t,root,"B",dict(env,Q38_WEAVE_MODE="verify"))
            (folder/"q38_weave/tw_live.py").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                d.files(t)

    def test_no_mix(self):
        x=runs([100000000]*3)
        with self.assertRaises(ValueError):
            d.score.three(x,unified=True)
        for a,b in x:
            b["wheel"]=d.WHEEL
        with self.assertRaises(ValueError):
            d.score.three(x)
        result=d.score.three(x,unified=True)
        self.assertTrue(result["throughput_threshold"])
        self.assertFalse(result["lossless"])
        x[0][1]["wheel"]=d.score.WHEELS[32]
        with self.assertRaises(ValueError):
            d.score.three(x,unified=True)

    def test_both_thresholds_use_exact_median(self):
        for gain,passed in ((299999999,False),(300000000,True)):
            pairs=runs([50000000,gain,400000000])
            for a,b in pairs:
                a["profile"]=b["profile"]=64
                b["wheel"]=d.WHEEL
            stats=d.score.three(pairs,unified=True)
            self.assertIs(stats["at_least_30_pct"],passed)
            self.assertTrue(stats["throughput_threshold"])

    def test_legacy_proof_rejected_for_unified_candidate(self):
        with TemporaryDirectory() as td:
            base=Path(td)
            proof=base/"gate.json"
            proof.write_text("{}")
            t=NS(k=32,d=base,unified=True,wire=Mock())
            t.wire.qualification.return_value={"candidate_source":{"sha256":d.score.WHEELS[32]}}
            t.wire.verify_ref.return_value=base/"old.whl"
            c=run162.client
            with patch.object(c,"bound"),patch.object(c,"input_path"),patch.object(d,"convert"):
                with self.assertRaisesRegex(ValueError,"wheel binding"):
                    c.qualification(t,base,proof,d.digest(proof))
            t.wire.qualification.assert_called_once()

    def test_worker_takeover(self):
        t=NS(k=64)
        receipt=dict(projection_rows=[7216],direct_calls=192,mixed_events=10,
                     resident=692,input_checks=0,output_checks=0)
        with patch.object(d,"files"),patch.object(d.ranks173,"workers") as read:
            read.return_value=receipt
            args=(t,Path("candidate"),[7216,7420],dict(mixed_steps=10))
            self.assertEqual(d.takeover(*args),(192,692))
            for bad in [dict(projection_rows=[]),dict(projection_rows=[7290]),dict(direct_calls=0),
                        dict(input_checks=1),dict(resident=0),dict(mixed_events=9)]:
                read.return_value=dict(receipt,**bad)
                with self.assertRaises(ValueError):
                    d.takeover(*args)

    def test_missing_proof_cannot_start(self):
        t=NS(h=Mock(),unified=True)
        with patch.object(run162.client,"bound",return_value={}),TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,"qualification"):
                run162.run(t,Path(td),Path(td)/"absent","bad","q32-r1-a")
            t.h.owner_dir.assert_not_called()
            t.h.start.assert_not_called()
