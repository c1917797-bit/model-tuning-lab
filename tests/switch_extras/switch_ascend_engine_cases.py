"""Source-only image fixtures and real spawn/Pipe tests with an isolated CPU engine double."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_engine as runner
    import switch_ascend_inventory as inv


CFG = dict(
    tp=2,
    dp=1,
    pp=1,
    max_num_seqs=8,
    max_num_batched_tokens=1024,
    max_model_len=4096,
    kv_cache_gib=1.5,
    prefix_cache=1,
    graph=0,
    mtp=0,
    prefill_chunk=128,
    batch=2,
    concurrency=2,
)


def _config(opts):
    def group(names):
        return NS(**{k: opts[k] for k in names.split()})

    model = group(
        "model tokenizer trust_remote_code dtype max_model_len enforce_eager generation_config"
    )
    model.multimodal_config = group("language_model_only")
    model.override_generation_config = {}
    model.dtype = "torch." + model.dtype
    return NS(
        model_config=model,
        parallel_config=group(
            "tensor_parallel_size pipeline_parallel_size data_parallel_size distributed_executor_backend"
        ),
        scheduler_config=NS(
            max_num_scheduled_tokens=None,
            **vars(
                group(
                    "max_num_seqs max_num_batched_tokens long_prefill_token_threshold enable_chunked_prefill async_scheduling"
                )
            ),
        ),
        cache_config=NS(
            mamba_cache_mode="none",
            **vars(group("kv_cache_memory_bytes enable_prefix_caching")),
        ),
        speculative_config=NS(**opts["speculative_config"]) if opts["speculative_config"] else None,
        compilation_config=NS(cudagraph_mode=NS(name="NONE" if opts["enforce_eager"] else "FULL")),
    )


def _fixture(root, release):
    """Populate only metadata and parseable module signatures, with unimportable sentinels."""
    registry = json.loads(runner.REGISTRY.read_bytes())[release]
    v = registry["versions"]
    packages = root / ("usr/local/python" + v["python"] + "/lib/python3.12/site-packages")
    packages.mkdir(parents=True)
    (root / "usr/local/Ascend" / ("cann-" + v["cann"])).mkdir(parents=True)
    for name in ("vllm", "vllm_ascend", "torch", "torch_npu", "transformers"):
        folder = packages / (name + "-" + v[name] + ".dist-info")
        folder.mkdir()
        (folder / "METADATA").write_text(f"Name: {name.replace('_', '-')}\nVersion: {v[name]}\n")
    _, paths = inv.paths(root)
    paths.update(inv.runtime_paths(root, release))

    def methods(*functions):
        return "".join("    def " + f + ": pass\n" for f in functions)

    rank = methods(
        "execute_model(self,scheduler_output,intermediate_tensors=None)",
        "sample_tokens(self,grammar_output)",
    )
    source = dict(
        engine="class LLMEngine:\n"
        + methods(
            "from_engine_args(engine_args)",
            "collective_rpc(self,method,timeout=None,args=(),kwargs=None)",
            "add_request(self,request_id,prompt,params)",
            "step(self)",
            "abort_request(self,request_ids,internal=False)",
            "get_tokenizer(self)",
            "has_unfinished_requests(self)",
            "reset_prefix_cache(self)",
        ),
        client="class InprocClient:\n" + methods("shutdown(self,timeout)"),
        worker="class NPUWorker:\n" + rank,
        runner="class NPUModelRunner:\n" + rank,
        profiler="def tensorboard_trace_handler(dir_name=None,worker_name=None,analyse_flag=True,async_mode=False): pass\n",
        groups="".join(f"def get_{x}_group(): pass\n" for x in ("tp", "pp", "dp", "world")),
        args="class EngineArgs:\n" + "".join("    " + key + ": object\n" for key in inv.FIELDS),
        input="",
        scheduler="class SchedulerConfig:\n    async_scheduling: bool\n    enable_chunked_prefill: bool\n    long_prefill_token_threshold: int\n",
    )
    for key, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "raise RuntimeError('image must not be imported')\n" + source.get(key, ""),
            encoding="utf-8",
        )
    return packages, paths


class Inventory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_two_image_layouts_require_original_source_hashes(self):
        for version in ("0.23.0", "0.30.0"):
            root = self.root / version
            _, paths = _fixture(root, version)
            result = inv.inspect_image(root)
            self.assertEqual(result["versions"]["vllm_ascend"], version)
            self.assertEqual(
                result["worker_pins"],
                {k: sha256(paths[k].read_bytes()).hexdigest() for k in ("worker", "runner")},
            )
            self.assertEqual(len(result["sources"]), 16 if version == "0.30.0" else 9)
            # Signatures alone never admit these synthetic image files.
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                runner.audit_image(root, version)
            recorded = root / "test-registry.json"
            recorded.write_text(json.dumps({version: result}))
            with patch.object(runner, "REGISTRY", recorded):
                self.assertEqual(runner.audit_image(root, version), result)
                paths["input"].write_text("raise RuntimeError('changed')\n")
                with self.assertRaises(ValueError):
                    runner.audit_image(root, version)

    def test_wrong_version_ambiguous_dist_and_api_drift(self):
        packages, paths = _fixture(self.root, "0.30.0")
        for key, before, after in (
            ("runner", "scheduler_output", "unknown_schedule"),
            ("profiler", "async_mode", "unsupported"),
            ("args", "max_num_seqs", "other"),
            ("scheduler", "async_scheduling", "other"),
        ):
            with self.subTest(key=key):
                original = paths[key].read_text()
                paths[key].write_text(original.replace(before, after))
                with self.assertRaises(ValueError):
                    inv.inspect_image(self.root)
                paths[key].write_text(original)
        (path,) = packages.glob("torch_npu-*.dist-info/METADATA")
        original = path.read_text()
        path.write_text(original.replace("post7", "post4"))
        with self.assertRaisesRegex(ValueError, "image stack"):
            inv.inspect_image(self.root)
        path.write_text(original)
        other = packages / "torch_npu-duplicate.dist-info"
        other.mkdir()
        (other / "METADATA").write_text(original)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            inv.inspect_image(self.root)


class Settings(unittest.TestCase):
    def test_options_are_consumed_and_observed(self):
        for graph, mtp in ((0, 0), (1, 3)):
            cfg = dict(CFG, graph=graph, mtp=mtp, pp=2, dp=2)
            options = runner.engine_args("local-model", cfg, bool(graph), 8)
            self.assertEqual(set(options), set(inv.FIELDS))
            self.assertIs(options["async_scheduling"], False)
            self.assertIs(options["trust_remote_code"], False)
            self.assertEqual(options["kv_cache_memory_bytes"], 3 * (1 << 29))
            self.assertEqual(options["long_prefill_token_threshold"], 128 if graph else 0)
            engine = NS(vllm_config=_config(options), log_stats=False)
            observed = runner.observed(engine, options)
            self.assertEqual(observed["graph_mode"], "FULL" if graph else "NONE")
            self.assertEqual(
                observed["settings"]["speculative_config"], options["speculative_config"]
            )

    def test_wrong_topology_unknown_knob_and_nonpositive_budget(self):
        for values in (
            dict(tp=1),
            dict(mtp=-1),
            dict(unknown=True),
            dict(kv_cache_gib=0),
            dict(gdn=1),
            dict(batch=0),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                runner.engine_args("local-model", dict(CFG, **values), True, 2)

    def test_actual_drift_overrides_launch_options(self):
        for section, key, value in (
            ("parallel_config", "tensor_parallel_size", 1),
            ("cache_config", "kv_cache_memory_bytes", 10),
            ("scheduler_config", "async_scheduling", True),
            ("model_config", "trust_remote_code", True),
            ("model_config", "tokenizer", "other"),
            ("speculative_config", "num_speculative_tokens", 9),
            ("compilation_config", "cudagraph_mode", NS(name="FULL")),
        ):
            with self.subTest(section=section, key=key):
                options = runner.engine_args("local-model", dict(CFG, mtp=2), True, 2)
                config = _config(options)
                setattr(getattr(config, section), key, value)
                with self.assertRaises(ValueError):
                    runner.observed(NS(vllm_config=config, log_stats=False), options)

    def test_unknown_graph_mode_must_not_look_compiled(self):
        for mode in (None, NS(name="UNKNOWN")):
            options = runner.engine_args("local-model", dict(CFG, graph=1), True, 2)
            config = _config(options)
            config.compilation_config.cudagraph_mode = mode
            with self.assertRaises(ValueError):
                runner.observed(NS(vllm_config=config, log_stats=False), options)


class _Args(NS):
    def __init__(self, **kw):
        super().__init__(override_generation_config={}, **kw)


class _Sampler(NS):
    def __init__(self, **kw):
        kw["stop"] = kw.get("stop") or []
        super().__init__(output_kind=NS(name="CUMULATIVE"), **kw)


class _CpuEngine:
    """No torch or accelerator imports. No model files or token generation."""

    fault = False

    @classmethod
    def from_engine_args(cls, args, *, enable_multiprocessing):
        if enable_multiprocessing:
            raise AssertionError
        self = cls()
        self.vllm_config = _config(vars(args))
        self.log_stats = not args.disable_log_stats
        self.engine_core = self
        self.path = Path(args.model)
        self.pending = {}
        return self

    def get_tokenizer(self):
        return self

    eos_token_id = 7
    chat_template = "fixture"

    def encode(self, text):
        if text == "slow":
            time.sleep(3)
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()

    def apply_chat_template(self, tokens):
        return tokens[0]

    def has_unfinished_requests(self):
        return bool(self.pending)

    def add_request(self, rid, prompt, params):
        if rid in self.pending or params.stop != []:
            raise ValueError("invalid or duplicate request")
        self.pending[rid] = prompt["prompt_token_ids"]
        return rid + "-1234ad29"

    def abort_request(self, request_ids):
        if type(request_ids) is not list:
            raise ValueError
        for rid in request_ids:
            self.pending.pop(rid)

    def step(self):
        rows = [
            NS(
                request_id=rid,
                prompt_token_ids=ids,
                num_cached_tokens=0,
                finished=True,
                outputs=[
                    NS(index=0, text="fixture", token_ids=(7,), finish_reason="stop", stop_reason=7)
                ],
            )
            for rid, ids in self.pending.items()
        ]
        self.pending.clear()
        return rows

    def reset_prefix_cache(self):
        return not self.pending

    def shutdown(self, timeout):
        with (self.path / "shutdown.log").open("a") as out:
            out.write(str(os.getpid()) + "\n")
        if self.fault:
            raise RuntimeError("fixture shutdown failure")


def _no_throttle():
    return False


def _fixture_review(engine, image, snapshot):
    # Keep the actual startup RPC, scheduling checks and child source comparison.
    # The CPU-only frontend has a synthetic synchronous engine core.
    opts = snapshot["settings"]
    engine._should_throttle_prefills = _no_throttle
    engine.scheduler = NS(
        schedule=_no_throttle,
        scheduler_config=deepcopy(engine.vllm_config.scheduler_config),
        max_num_scheduled_tokens=opts["max_num_batched_tokens"],
        max_num_running_reqs=opts["max_num_seqs"],
        max_model_len=opts["max_model_len"],
        has_mamba_layers=True,
        need_mamba_block_aligned_split=False,
    )
    pin = sha256(Path(__file__).read_bytes()).hexdigest()
    image = dict(
        image,
        sources=dict(image["sources"], v1_core=pin, v1_scheduler=pin),
        worker_pins=engine.worker_sources,
    )
    return _startup(engine, image, snapshot)


_startup = runner._review_runtime


def _cpu_child(pipe, job):
    # This function is the only test process target. Keep the actual IPC handler, but give
    # its isolated interpreter only local doubles for imports, source checks and image reads.
    if not job.get("fixture"):
        raise AssertionError
    _CpuEngine.fault = job.get("shutdown_fault", False)
    double = ModuleType("vllm")
    double.LLMEngine, double.EngineArgs, double.SamplingParams = _CpuEngine, _Args, _Sampler
    aliases = (
        "vllm",
        "vllm.v1",
        "vllm.v1.engine",
        "vllm.v1.engine.llm_engine",
        "vllm.engine",
        "vllm.engine.arg_utils",
    )
    with (
        patch.dict(sys.modules, {name: double for name in aliases}),
        patch.object(runner, "audit_image", return_value=job["image"]),
        patch.object(runner, "_review_runtime", _fixture_review),
        patch.object(runner.os, "setsid", create=True),
    ):
        runner._child(pipe, job)


class _Meter:
    def __init__(self, job):
        self.grant = {k: deepcopy(job[k]) for k in ("scope", "expires_unix_ns", "resources")}
        self.active = True

    def guard(self):
        if not self.active:
            raise ValueError("lost ownership")


class Process(unittest.TestCase):
    def setUp(self):
        env = patch.object(sys, "path", [SCRIPTS, str(Path(__file__).parent), *sys.path])
        env.start()
        self.addCleanup(env.stop)
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        pin = sha256(Path(__file__).read_bytes()).hexdigest()
        self.job = dict(
            fixture=True,
            options=runner.engine_args(self.root, CFG, True, 2),
            release="fixture",
            image=dict(
                versions={"python": sys.version.split()[0]}, sources={"engine": pin, "args": pin}
            ),
            stops=[7],
            expires_unix_ns=time.time_ns() + 60_000_000_000,
            resources=[0, 1],
            scope="ascend",
            visible="0,1",
            physical="0,1",
            shutdown_s=5,
        )
        self.meter = _Meter(self.job)

    def launch(self):
        instance = runner.Engine(self.meter, self.job, 12)
        self.addCleanup(instance._stop)
        self.instance = instance
        # No production target can run here. The spawned child substitutes its CPU-only
        # fixtures before calling the real message loop and never loads driver modules.
        with (
            patch.object(runner, "sys", NS(platform="linux")),
            patch.object(runner, "_child", _cpu_child),
            patch.dict(
                os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "0,1", "ASCEND_VISIBLE_DEVICES": "0,1"}
            ),
        ):
            return instance.launch()

    def shutdowns(self):
        return (self.root / "shutdown.log").read_text().splitlines()

    def test_denial_precedes_process_creation(self):
        for key, value in (
            ("visible", "1,0"),
            ("physical", "1"),
            ("resources", [1]),
            ("scope", "cpu_test"),
            ("expires_unix_ns", 0),
        ):
            with (
                self.subTest(key=key),
                patch.dict(self.job, {key: value}),
                patch.object(runner.multiprocessing, "get_context", side_effect=AssertionError),
            ):
                with self.assertRaisesRegex(ValueError, "ownership"):
                    self.launch()
                self.assertIsNone(self.instance.proc)
        self.meter.active = False
        with self.assertRaises(ValueError):
            self.launch()
        self.assertIsNone(self.instance.proc)

    def test_process_identity_and_queue_lifecycle(self):
        h = self.launch()
        self.assertNotEqual(h.proc.pid, os.getpid())
        self.assertEqual(h.verify()["pid"], h.proc.pid)
        self.assertEqual(h.ready["eos"], 7)
        self.assertEqual(h.ready["template_sha256"], runner.digest("fixture"))
        self.assertEqual(h.apply_chat_template(["sentinel"]), "sentinel")
        self.assertEqual(h.decode(h.encode("two")), "two")
        self.assertTrue(h.reset_prefix_cache())
        params = h.sampling_factory(temperature=0.0, seed=0, max_tokens=1)
        self.assertIsNone(params.stop)
        self.assertEqual(
            h.add_request("first", {"prompt_token_ids": [3]}, params), "first-1234ad29"
        )
        self.assertTrue(h.has_unfinished_requests())
        h.abort_request("first")
        self.assertFalse(h.has_unfinished_requests())
        h.add_request("second", {"prompt_token_ids": [5, 8]}, params)
        (row,) = h.step()
        self.assertEqual(
            (row.request_id, row.prompt_token_ids, row.outputs[0].token_ids),
            ("second", [5, 8], [7]),
        )
        self.assertTrue(h.close())
        self.assertFalse(h.proc.is_alive())
        self.assertFalse(h.close())
        self.assertEqual(self.shutdowns(), [str(h.proc.pid)])
        with self.assertRaises(ValueError):
            h.step()

    def test_expired_meter_rechecked_after_launch(self):
        h = self.launch()
        self.meter.active = False
        with self.assertRaisesRegex(ValueError, "ownership"):
            h.step()
        self.assertTrue(h.close())

    def test_incompatible_source_stops_child_before_engine_creation(self):
        self.job["image"]["sources"]["engine"] = "b" * 64
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            self.launch()
        self.assertTrue(self.instance.closed)
        self.assertFalse(self.instance.proc.is_alive())
        self.assertFalse((self.root / "shutdown.log").exists())

    def test_incompatible_eos_stops_created_engine_before_ready(self):
        self.job["stops"] = [5]
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            self.launch()
        self.assertIsNone(self.instance.ready)
        self.assertTrue(self.instance.closed)
        self.assertFalse(self.instance.proc.is_alive())
        self.assertEqual(self.shutdowns(), [str(self.instance.proc.pid)])

    def test_different_python_version_is_rejected_by_real_message_loop(self):
        self.job["image"]["versions"]["python"] = "0.0.0"
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            self.launch()
        self.assertIsNone(self.instance.ready)
        self.assertTrue(self.instance.closed)
        self.assertFalse((self.root / "shutdown.log").exists())

    def test_nonempty_queue_is_not_a_release_and_shutdown_only_once(self):
        h = self.launch()
        h.add_request("pending", {"prompt_token_ids": [2]}, h.sampling_factory())
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            h.close()
        self.assertTrue(h.closed)
        self.assertFalse(h.proc.is_alive())
        self.assertEqual(self.shutdowns(), [str(h.proc.pid)])

    def test_duplicate_submission_breaks_session(self):
        h = self.launch()
        for_submit = ("slot", {"prompt_token_ids": [1]}, h.sampling_factory())
        h.add_request(*for_submit)
        with self.assertRaisesRegex(RuntimeError, "ValueError"):
            h.add_request(*for_submit)
        self.assertTrue(h.closed)
        self.assertFalse(h.proc.is_alive())
        self.assertEqual(self.shutdowns(), [str(h.proc.pid)])

    def test_late_reply_is_never_reused(self):
        h = self.launch()
        h.timeout = 0.05
        with self.assertRaises(TimeoutError):
            h.encode("slow")
        self.assertTrue(h.closed)
        self.assertFalse(h.proc.is_alive())
        with self.assertRaisesRegex(ValueError, "no longer live"):
            h.step()

    def test_failed_shutdown_is_not_repeated_in_finally(self):
        self.job["shutdown_fault"] = True
        h = self.launch()
        with self.assertRaisesRegex(RuntimeError, "RuntimeError"):
            h.close()
        self.assertTrue(h.closed)
        self.assertEqual(self.shutdowns(), [str(h.proc.pid)])

    def test_sampling_mismatch_never_reaches_add_request(self):
        model = NS(add_request=self.fail)
        sample = runner.Engine.sampling_factory(temperature=0.0)

        def changed(**kw):
            return _Sampler(**dict(kw, temperature=1.0))

        with self.assertRaisesRegex(ValueError, "sampling"):
            runner._dispatch(model, changed, "add_request", ("rid", {}, sample), {})
        sample.output_kind = "DELTA"
        with self.assertRaises(ValueError):
            runner._dispatch(model, _Sampler, "add_request", ("rid", {}, sample), {})
        with self.assertRaisesRegex(ValueError, "unknown engine"):
            runner._dispatch(model, _Sampler, "unsupported", (), {})


if __name__ == "__main__":
    unittest.main()
