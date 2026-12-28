"""CPU-only integration checks for the 0.3.0 plugin's device-routing code.

Exercise the real wrappers with TP rank 2 on logical NPU 1 (physical NPU 7).
No vLLM, accelerator libraries, model weights or NPU are required. The stubs
do not validate arithmetic or the performance of device kernels.
"""
from collections import namedtuple
from contextlib import ExitStack
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


SRC = (Path(__file__).resolve().parents[2] /
       "releases/q38_weave/0.3.0/plugin/src/q38_weave")
Device = namedtuple("Device", "type index")


class PortableWorker(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.patch = stack.enter_context
        self.patch(patch.dict(os.environ, Q38_WEAVE_DIR=str(self.root),
                              Q38_WEAVE_MODE="measure", HCCL_DETERMINISTIC="true"))
        os.environ.pop("Q38_TW_RESTORE", None)
        self.ordinal = 1
        self.group = NS(rank_in_group=2, world_size=4)
        self.torch = NS(
            npu=NS(current_device=lambda: self.ordinal, device_count=lambda: 4,
                   is_current_stream_capturing=lambda: False, synchronize=Mock(), Stream=Mock()),
            distributed=NS(get_world_size=lambda: 4, get_rank=lambda: 2), device=Device)

        class Runner:
            device = Device("npu", 1)
            input_batch = NS(req_ids=["decode", "prefill"], num_computed_tokens_cpu=[32, 0],
                             num_prompt_tokens=[32, 8192])
            query_start_loc = NS(np=[0, 2, 7168])

            def _model_forward(self):
                return "native"

            def profile_run(self):
                raise AssertionError("unexpected profile")

        class Worker:
            def init_device(self):
                pass

            def load_model(self):
                pass

        self.runner, self.worker = Runner, Worker
        # Alias the release package, so another test's imported development tree
        # cannot accidentally satisfy these checks or retain one of our hooks.
        name = "_q38_portability_test"
        self.patch(patch.dict(sys.modules, {
            "torch": self.torch, "torch_npu": NS(),
            "vllm.distributed": NS(get_tp_group=lambda: self.group),
            "vllm_ascend.worker.worker": NS(NPUWorker=Worker),
            "vllm_ascend.worker.model_runner_v1": NS(NPUModelRunner=Runner),
            "npugraph_ex._acl_concrete_graph.acl_graph": NS(AclGraph=object),
        }))
        spec = importlib.util.spec_from_file_location(name, SRC/"__init__.py",
                                                     submodule_search_locations=[str(SRC)])
        self.package = importlib.util.module_from_spec(spec)
        sys.modules[name] = self.package
        spec.loader.exec_module(self.package)
        self.live, self.pack, self.vtc, device = (
            importlib.import_module(name+"."+mod) for mod in ("tw_live", "pack38", "vtc22", "device"))
        self.physical = self.patch(patch.object(device, "physical", return_value=7))
        for module in (self.live, self.pack, self.vtc):
            self.patch(patch.object(module, "version", return_value="0.30.0"))
        # The real projection hook keeps an open JSONL handle for its lifetime.
        # Close that handle before removing the temporary directory on Windows.
        original = Path.open

        def tracked(path, mode="r", *args, **kwargs):
            f = original(path, mode, *args, **kwargs)
            if "x" in mode:
                stack.callback(f.close)
            return f

        self.patch(patch.object(Path, "open", tracked))

    def test_mixed_projection_cache_is_bound_to_execution_device(self):
        block = self.patch(patch.object(self.live, "Block"))
        block.return_value.run.return_value = "woven"
        block.return_value.done = range(63)
        self.patch(patch.object(self.live, "table", return_value={}))
        indices = self.patch(patch.object(self.live.flow, "indices", return_value=()))
        self.live._install_stream(extended=False)
        runner = self.runner()
        runner.model = NS(model=NS(layers=[]))
        # A non-mixed request must still bypass the plugin.
        batch = runner.input_batch
        with patch.object(batch, "num_computed_tokens_cpu", [0, 0]):
            self.assertEqual(runner._model_forward(), "native")
        indices.assert_not_called()
        for _ in range(2):
            self.assertEqual(runner._model_forward(), "woven")
        indices.assert_called_once_with(self.torch, "npu:1", 7168, 2304)
        self.torch.npu.Stream.assert_called_once()
        data = (self.root/"rank-2.jsonl").read_text(encoding="utf-8").splitlines()
        self.assert_mapping(json.loads(data[0]))
        self.assertEqual(json.loads(data[1])["calls"], 63)
        # Both runtime and runner move together. The old cached stream and
        # indices still belong to NPU 1 and must not be used on NPU 3.
        self.ordinal = 3
        runner.device = Device("npu", 3)
        with self.assertRaises(RuntimeError):
            runner._model_forward()
        self.assertEqual(block.call_count, 2)
        self.assertEqual(indices.call_count, 1)

    def test_resident_packing_separates_device_from_rank(self):
        raw = b"fixture index"
        (self.root/"model.safetensors.index.json").write_bytes(raw)
        self.patch(patch.object(self.pack, "INDEX", sha256(raw).hexdigest()))
        convert = self.patch(patch.object(self.pack, "_pack", return_value={}))
        validate = self.patch(patch.object(self.pack, "verify_receipt", return_value=True))
        receipt = self.pack.pack(object(), model_dir=self.root)
        convert.assert_called_once()
        self.assertEqual(convert.call_args.args[3], Device("npu", 1))
        self.assert_mapping(receipt)
        validate.assert_called_once_with(receipt)

    def assert_mapping(self, row):
        self.assertEqual((row["rank"], row["logical"], row["physical"]), (2, 1, 7))
        self.assertTrue(self.physical.called)
        self.assertTrue(all(c.args == (1,) for c in self.physical.call_args_list))

    def test_explicit_registration_is_lazy_and_idempotent(self):
        os.environ["VLLM_PLUGINS"] = "ascend,q38_weave"
        native = self.worker.init_device
        self.package.register()
        registered = self.worker.init_device
        self.assertIsNot(registered, native)
        self.package.register()
        self.assertIs(self.worker.init_device, registered)
        self.physical.assert_not_called()

    def test_gdn_attach_records_mapping_without_selecting_a_device(self):
        # Supply minimal vLLM module identities for the actual attach path.
        # The kernel compiler and bind step are outside this mapping test.
        target, plugin, context, gdn, builder = [NS() for _ in range(5)]
        modules = {"qwen_gdn_linear_attn.py": target, "patch_qwen3_5.py": plugin,
                   "forward_context.py": context, "gdn.py": gdn, "gdn_attn_builder.py": builder}
        self.assertEqual(set(modules), set(self.vtc.PINS))
        pins = {}
        for name, module in modules.items():
            f = self.root/name
            f.write_bytes(b"fixture")
            module.__file__ = str(f)
            pins[name] = self.vtc.digest(f)
        plugin._GDN_PATCH_TARGET = target.QwenGatedDeltaNetAttention = object()
        context.get_forward_context = Mock()
        core = FunctionType((lambda: None).__code__, vars(gdn))
        build = FunctionType((lambda: None).__code__, vars(builder))
        gdn.AscendGatedDeltaNetAttention = NS(_forward_core=core)
        builder.AscendGDNAttentionMetadataBuilder = NS(build=build)
        builder.AscendGDNHostMetadataBuilder = object()
        sys.modules["vllm.distributed"].get_pcp_group = lambda: NS(world_size=1)
        self.patch(patch.dict(sys.modules, {
            "vllm": NS(forward_context=context),
            "vllm.model_executor.layers.mamba.gdn": NS(qwen_gdn_linear_attn=target),
            "vllm_ascend.patch.worker.patch_qwen3_5": plugin,
            "vllm_ascend.ops": NS(gdn=gdn, gdn_attn_builder=builder),
        }))
        bind = self.patch(patch.object(self.vtc, "bind"))
        self.patch(patch.object(self.vtc, "compile_core"))
        self.patch(patch.object(self.vtc, "PINS", pins))
        # Windows does not expose POSIX permission bits on a temp directory.
        if os.name == "nt":
            stat = Path.stat
            self.patch(patch.object(Path, "stat", lambda p, *a, **kw:
                NS(st_mode=0o40700) if p == self.root else stat(p, *a, **kw)))
        worker = NS(model_runner=self.runner(),
                    vllm_config=NS(compilation_config=NS(static_forward_context={})))
        self.vtc.attach(worker, "measure", self.root, guarded=True)
        bind.assert_called_once()
        data = (self.root/"vtc22-2.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(r)["event"] for r in data], ["init", "bound"])
        self.assert_mapping(json.loads(data[0]))

    def test_inactive_plugin_leaves_worker_unchanged(self):
        original = self.worker.init_device
        for allowlist in (None, "", "ascend", "ascend,q38_weave_other"):
            with self.subTest(allowlist=allowlist):
                if allowlist is None:
                    os.environ.pop("VLLM_PLUGINS", None)
                else:
                    os.environ["VLLM_PLUGINS"] = allowlist
                self.package.register()
                self.assertIs(self.worker.init_device, original)
        self.physical.assert_not_called()


if __name__ == "__main__":
    unittest.main()
