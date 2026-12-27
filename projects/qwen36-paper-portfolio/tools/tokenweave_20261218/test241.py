import unittest
from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch
import guard241


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        class Runner:
            device = "npu:0"
            max_num_tokens = 8064

            def profile_run(self):
                return "stock"

        class Worker:
            model_runner = Runner()
            model_config = SimpleNamespace(max_model_len=66048)
            cache_config = SimpleNamespace(num_gpu_blocks_override=None, kv_cache_memory_bytes=None,
                                             gpu_memory_utilization=0.94)

            def compile_or_warm_up_model(self):
                return "warmed"

        def addon(extended):
            f = Runner.profile_run

            @wraps(f)
            def old_probe(self):
                return "additive"
            Runner.profile_run = old_probe

        self.live = SimpleNamespace(_install_stream=addon)
        self.free = 1024
        self.calls = []
        def empty(n, **kwargs):
            self.calls.append(n)
            return SimpleNamespace(numel=lambda: n)
        torch = SimpleNamespace(empty=empty, uint8="byte", npu=SimpleNamespace(
            synchronize=lambda: None, empty_cache=lambda: None,
            mem_get_info=lambda: (self.free << 20,30196 << 20)))
        guard241.install_admission(Worker,Runner,self.live,torch)
        self.worker = Worker()

    @patch.dict("os.environ", {"Q38_WEAVE_MODE":"measure"})
    def test_post_warmup_and_no_override(self):
        self.live._install_stream(True)
        self.assertEqual(self.worker.model_runner.profile_run(), "stock")
        with patch("builtins.print"):
            self.assertEqual(self.worker.compile_or_warm_up_model(), "warmed")
        self.assertEqual(self.calls, [945 << 20])
        self.worker.cache_config.num_gpu_blocks_override=924
        with self.assertRaises(RuntimeError):
            self.worker.compile_or_warm_up_model()

    @patch.dict("os.environ", {"Q38_WEAVE_MODE":"measure"})
    def test_under_pressure(self):
        self.live._install_stream(True)
        self.free = 952
        with self.assertRaises(RuntimeError):
            self.worker.compile_or_warm_up_model()
        self.assertFalse(self.calls)

    def test_unqualified(self):
        with patch.dict("os.environ", {"Q38_WEAVE_MODE":"verify"}):
            with self.assertRaises(RuntimeError):
                self.live._install_stream(True)
        with patch.dict("os.environ", {"Q38_WEAVE_MODE":"measure"}):
            with self.assertRaises(RuntimeError):
                self.live._install_stream(False)
        with self.assertRaises(RuntimeError):
            self.worker.compile_or_warm_up_model()
