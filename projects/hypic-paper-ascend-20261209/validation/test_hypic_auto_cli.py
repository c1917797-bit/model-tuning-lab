"""CLI-only tests with tiny stand-ins for vLLM 0.30.0's parser hooks."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest


class CLI(unittest.TestCase):
    def setUp(self):
        src=Path(__file__).resolve().parents[1]/"monkeypatch/hypic-prefix/hypic_prefix/__init__.py"
        spec=importlib.util.spec_from_file_location("temp_hypic_cli",src)
        plugin=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)
        self.plugin=plugin
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log=Path(tmp.name)/"events"
        class Engine:
            @staticmethod
            def add_cli_args(parser):
                parser.set_defaults(tensor_parallel_size=4,pipeline_parallel_size=1,data_parallel_size=1,
                                    enable_prefix_caching=True,mamba_cache_mode="align",
                                    enable_chunked_prefill=False,async_scheduling=False)
                return parser

            @classmethod
            def from_cli_args(cls,args):
                return args

        self.engine=Engine
        for item in (patch.dict(os.environ,{"HYPIC_TRACE_DIR":str(self.log)},clear=True),
                     patch.dict(sys.modules,{"vllm.engine.arg_utils":SimpleNamespace(EngineArgs=Engine),
                                             "temp_hypic_cli":plugin}),
                     patch.object(plugin,"version",return_value="0.30.0+local"),
                     patch.object(plugin,"_runtime")):
            item.start()
            self.addCleanup(item.stop)
        plugin.register()
        plugin.register()

    def parse(self,*options):
        return self.engine.add_cli_args(argparse.ArgumentParser()).parse_args(options)

    def test_default_no_install(self):
        args=self.engine.from_cli_args(self.parse())
        self.plugin._runtime.assert_not_called()
        self.assertTrue(args.enable_prefix_caching)
        self.assertFalse(self.log.exists())
        self.assertNotIn("X_PREFIX_DIR",os.environ)

    def test_single_flag(self):
        args=self.engine.from_cli_args(self.parse("--enable-hypic"))
        self.assertTrue(args.enable_chunked_prefill and args.async_scheduling)
        self.assertEqual(args.mamba_cache_mode,"none")
        self.assertFalse(args.enable_prefix_caching)
        self.assertEqual(Path(os.environ["X_PREFIX_DIR"]),self.log.resolve())
        self.assertTrue(self.log.is_dir())
        self.plugin._runtime.assert_called_once()

    def test_aligned_flag(self):
        args=self.engine.from_cli_args(self.parse("--enable-hypic-aligned"))
        self.assertTrue(args.enable_hypic_aligned and not args.enable_hypic)
        self.assertEqual(os.environ["HYPIC_NATIVE_BOUNDARIES"],"1")
        self.plugin._runtime.assert_called_once()

    def test_respect_fixed_threshold(self):
        args=self.parse("--enable-hypic-aligned")
        args.long_prefill_token_threshold=16384
        self.assertFalse(self.engine.from_cli_args(args).enable_chunked_prefill)

    def test_incompatible_inputs(self):
        for k,v in (("tensor_parallel_size",2),("data_parallel_size",2),("speculative_config",{"method":"mtp"}),
                    ("enable_lora",True),("kv_transfer_config",{"enabled":True})):
            args=self.parse("--enable-hypic")
            setattr(args,k,v)
            with self.assertRaises(ValueError):
                self.engine.from_cli_args(args)
        with patch.object(self.plugin,"version",return_value="0.23.0"), self.assertRaises(RuntimeError):
            self.engine.from_cli_args(self.parse("--enable-hypic"))
        self.plugin._runtime.assert_not_called()

    def test_refuse_reused_evidence_dir(self):
        self.log.mkdir()
        with self.assertRaises(FileExistsError):
            self.engine.from_cli_args(self.parse("--enable-hypic"))


if __name__=="__main__":
    unittest.main()
