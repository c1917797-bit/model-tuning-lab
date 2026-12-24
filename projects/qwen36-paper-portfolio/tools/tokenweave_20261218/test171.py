from hashlib import sha256
from pathlib import Path
import unittest
import zipfile
import sys
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

P = Path(__file__).resolve().parents[2] / "plugin/q38_weave"
W = P / "wheels/q38_weave-0.2.0-py3-none-any.whl"


class Unified(unittest.TestCase):
    def test_artifact(self):
        for line in (P/"SHA256SUMS").read_text().splitlines():
            h, name = line.split("  ")
            self.assertEqual(sha256((P/name).read_bytes()).hexdigest(), h)
        with zipfile.ZipFile(W) as z:
            py = {p.name:p.read_bytes() for p in (P/"src/q38_weave").glob("*.py")}
            self.assertEqual({name for name in z.namelist() if name.endswith(".py")},
                             {"q38_weave/"+name for name in py})
            for name,data in py.items():
                self.assertEqual(z.read("q38_weave/"+name), data)
            self.assertEqual(z.read("q38_weave-0.2.0.dist-info/entry_points.txt").decode().splitlines(),
                             ["[vllm.general_plugins]", "q38_weave = q38_weave:register"])

    def test_routing(self):
        with patch.object(sys, "path", [str(W), *sys.path]), patch.dict(sys.modules):
            import q38_weave as p
            self.assertIn(W.name,p.__file__)
            cfg = NS(parallel_config=NS(tensor_parallel_size=4),
                     scheduler_config=NS(max_num_batched_tokens=8064,max_num_seqs=32))
            worker = NS(use_v2_model_runner=False, vllm_config=cfg,
                        model_config=NS(hf_text_config=NS(hidden_size=5120,num_hidden_layers=64)))
            for limit in (33280,66048):
                worker.model_config.max_model_len=limit
                self.assertEqual(p._profile(worker),limit)
            for limit in (32768,65536,0,-1,None,"33280"):
                worker.model_config.max_model_len=limit
                with self.assertRaises(RuntimeError):
                    p._profile(worker)
            worker.model_config.max_model_len=33280
            cfg.parallel_config.tensor_parallel_size=2
            with self.assertRaises(RuntimeError):
                p._profile(worker)
            with patch.dict(os.environ,VLLM_PLUGINS="ascend"):
                p.register()
