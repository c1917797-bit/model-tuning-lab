"""Offline tests of the shipped 0.2.1 wheel, with no vLLM imports on stock."""
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
import zipfile

from bind242 import OLD, WHEEL


ROOT = Path(__file__).resolve().parents[2] / "plugin/q38_weave"
WH = ROOT / "wheels/q38_weave-0.2.1-py3-none-any.whl"
PREVIOUS = WH.with_name(WH.name.replace("0.2.1", "0.2.0"))


class Integrated(unittest.TestCase):
    def test_inventory(self):
        for path, digest in [(WH, WHEEL), (PREVIOUS, OLD)]:
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), digest)
        with zipfile.ZipFile(WH) as cur, zipfile.ZipFile(PREVIOUS) as old:
            names = {n for n in cur.namelist() if n.endswith(".py")}
            self.assertEqual(names, {n for n in old.namelist() if n.endswith(".py")})
            self.assertEqual({n for n in names if cur.read(n) != old.read(n)},
                             {"q38_weave/__init__.py", "q38_weave/tw_live.py"})
            source = cur.read("q38_weave/tw_live.py")
            for marker in (b"reset_peak_memory_stats", b"NPUGraph.replay", b"tw_memory241"):
                self.assertNotIn(marker, source)

    def setUp(self):
        class Runner:
            device = "npu:0"
            max_num_tokens = 8064
            def execute_model(self, schedule, key=None):
                return schedule.total_num_scheduled_tokens, key

        class Worker:
            model_runner = Runner()
            model_config = NS(max_model_len=66048)
            cache_config = NS(num_gpu_blocks_override=None, kv_cache_memory_bytes=None,
                              gpu_memory_utilization=0.94)
            def compile_or_warm_up_model(self):
                return "warm"

        self.calls = []
        self.free = 1024
        def alloc(n, **kwargs):
            self.calls.append(n)
            return NS(numel=lambda:n)
        fake = NS(npu=NS(synchronize=lambda:None, empty_cache=lambda:self.calls.append("trim"),
                         mem_get_info=lambda:(self.free<<20,30196<<20)), empty=alloc, uint8="byte")
        with patch.object(sys, "path", [str(WH), *sys.path]), patch.dict(sys.modules):
            from q38_weave import tw_live
            self.assertIn(WH.name,tw_live.__file__)
            sys.modules["vllm_ascend.worker.worker"] = NS(NPUWorker=Worker)
            tw_live._install_long_workspace(Runner, fake)
            tw_live._install_long_workspace(Runner, fake)
        self.worker = Worker()

    def test_bound_and_order(self):
        with patch("builtins.print"):
            self.assertEqual(self.worker.compile_or_warm_up_model(), "warm")
        self.assertEqual(self.calls, ["trim", 945<<20, "trim"])
        self.calls.clear()
        for n, rows, cuts in [(8064,[8064],0),(22,[2]*11,0),(7170,[7168,2],1),
                              (7188,[7168]+[2]*10,1),(7187,[7168]+[2]*9+[1],2),
                              (7187,[7168]+[2]*9+[1],2)]:
            s = NS(total_num_scheduled_tokens=n,num_scheduled_tokens=dict(enumerate(rows)))
            self.assertEqual(self.worker.model_runner.execute_model(s,key=1),(n,1))
            self.assertEqual(self.calls, ["trim"]*cuts)

    def test_admission(self):
        cfg = self.worker.cache_config
        for key,value in [("num_gpu_blocks_override",924),("kv_cache_memory_bytes",10),
                          ("gpu_memory_utilization",0.95)]:
            with patch.object(cfg,key,value), self.assertRaises(RuntimeError):
                self.worker.compile_or_warm_up_model()
        self.free = 952
        with self.assertRaises(RuntimeError):
            self.worker.compile_or_warm_up_model()
        self.assertEqual(self.calls, ["trim"])
