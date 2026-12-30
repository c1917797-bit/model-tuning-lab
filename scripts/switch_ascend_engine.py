"""Launch a synchronous V1 engine inside its own spawned Linux process after admission."""

from copy import deepcopy
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import switch_ascend_inventory as inventory
import switch_ascend_pipeline as pipeline
import switch_ascend_probe_worker as rank_probe
from switch_trial import digest, require

REGISTRY = Path(__file__).resolve().parents[1] / "configs/switch_ascend_images.json"


def audit_image(root, release):
    image = inventory.inspect_image(root)
    record = json.loads(REGISTRY.read_bytes())[release]
    require(
        all(image[k] == record[k] for k in ("versions", "sources")),
        "unreviewed image source or stack",
    )
    return image


def engine_args(path, cfg, chunked, devices):
    """No framework import here. Refuse knobs not consumed by this launcher."""
    fields = set(
        "tp pp dp max_num_seqs max_num_batched_tokens max_model_len kv_cache_gib prefix_cache graph mtp prefill_chunk batch concurrency gdn".split()
    )
    require(
        not cfg.keys() - fields
        and type(chunked) is bool
        and all(
            type(cfg[k]) is int and cfg[k] > 0
            for k in (
                "tp",
                "pp",
                "dp",
                "max_num_seqs",
                "max_num_batched_tokens",
                "max_model_len",
                "prefill_chunk",
                "batch",
            )
        )
        and cfg["tp"] * cfg["pp"] * cfg["dp"] == devices
        and cfg.get("gdn", 0) == 0
        and type(cfg["graph"]) is int
        and cfg["graph"] in (0, 1)
        and type(cfg["prefix_cache"]) is int
        and cfg["prefix_cache"] in (0, 1)
        and type(cfg["mtp"]) is int
        and cfg["mtp"] >= 0
        and type(cfg["kv_cache_gib"]) in (int, float)
        and 0 < cfg["kv_cache_gib"] < 1024
        and cfg.get("concurrency", cfg["batch"]) > 0,
        "unbound configuration or rank count",
    )
    return dict(
        model=str(path),
        tokenizer=str(path),
        trust_remote_code=False,
        dtype="bfloat16",
        tensor_parallel_size=cfg["tp"],
        pipeline_parallel_size=cfg["pp"],
        data_parallel_size=cfg["dp"],
        distributed_executor_backend="mp",
        max_model_len=cfg["max_model_len"],
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        kv_cache_memory_bytes=rank_probe.cache_bytes(cfg["kv_cache_gib"]),
        long_prefill_token_threshold=cfg["prefill_chunk"] if chunked else 0,
        enforce_eager=not bool(cfg["graph"]),
        enable_prefix_caching=bool(cfg["prefix_cache"]),
        enable_chunked_prefill=chunked,
        async_scheduling=False,
        disable_log_stats=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": cfg["mtp"]}
        if cfg["mtp"]
        else None,
        language_model_only=True,
        generation_config="vllm",
    )


def sync_issues(options) -> list[str]:
    """Assess effective options for this one synchronous frontend, without environment reads."""
    reasons = []
    # LLMEngine initializes its DP group before engine_core. A single spawned
    # frontend cannot provide the other ranks, even if it has enough TP workers.
    if options["data_parallel_size"] != 1:
        reasons.append("dp_frontends_required")
    budget = options["max_num_batched_tokens"]
    context = options["max_model_len"]
    enabled, threshold = options["enable_chunked_prefill"], options["long_prefill_token_threshold"]
    if not enabled and budget < context:
        reasons.append("unchunked_context_budget")
    if budget < options["max_num_seqs"]:
        reasons.append("sequence_budget")
    if (
        type(enabled) is not bool
        or type(threshold) is not int
        or (threshold <= 0 if enabled else threshold != 0)
    ):
        reasons.append("prefill_threshold_mode")
    elif threshold > context:
        reasons.append("prefill_threshold_context")
    return reasons


def _require_sync(options):
    issues = sync_issues(options)
    require(not issues, "incompatible synchronous engine: " + ", ".join(issues))
    # ParallelConfig falls back to VLLM_DP_* even for an explicit DP size of one.
    for key, expected in (
        ("VLLM_DP_SIZE", "1"),
        ("VLLM_DP_RANK", "0"),
        ("VLLM_DP_RANK_LOCAL", "0"),
    ):
        require(os.getenv(key, expected) == expected, "conflicting DP environment: " + key)


def mapped_devices(physical, visible, resources):
    """Translate the ordered runtime mask through the unchanged container mask."""
    require(type(physical) is str and type(visible) is str, "missing explicit physical mapping")

    def numbers(value):
        parts = value.split(",")
        require(
            all(p.isascii() and p.isdecimal() and str(int(p)) == p for p in parts)
            and len(set(parts)) == len(parts),
            "ambiguous accelerator map",
        )
        return list(map(int, parts))

    outer, inner = numbers(physical), numbers(visible)
    require(
        type(resources) is list
        and all(type(i) is int for i in resources)
        and all(i < len(outer) for i in inner)
        and [outer[i] for i in inner] == resources,
        "visible resources differ from scheduler grant",
    )
    return inner


def _partitions(job, replicas):
    options = job["options"]
    tp, pp = options["tensor_parallel_size"], options["pipeline_parallel_size"]
    logical = mapped_devices(job["physical"], job["visible"], job["resources"])
    require(
        type(replicas) is int
        and replicas > 1
        and all(type(n) is int and n > 0 for n in (tp, pp))
        and tp * pp * replicas == len(logical),
        "invalid external DP topology",
    )
    width = tp * pp
    result = []
    for replica in range(replicas):
        group = slice(replica * width, (replica + 1) * width)
        result.append(
            dict(
                replica=replica,
                replicas=replicas,
                visible=",".join(map(str, logical[group])),
                resources=job["resources"][group],
            )
        )
    return result


def partition_jobs(job):
    """Plan independent synchronous frontends without changing the common grant or parent."""
    require("partition" not in job, "nested external DP partition")
    partitions = _partitions(job, job["options"]["data_parallel_size"])
    jobs = []
    for part in partitions:
        child = deepcopy(job)
        child["options"]["data_parallel_size"] = 1
        child["partition"] = part
        jobs.append(child)
    return jobs


def _require_visibility(job):
    if "partition" in job:
        require(
            os.getenv("ASCEND_VISIBLE_DEVICES") == job["physical"]
            and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == job["partition"]["visible"],
            "changed external DP device visibility",
        )


def _require_launch(job):
    """Reject a changed execution policy or worker count before starting a process."""
    opts = job["options"]
    require(opts.keys() == set(inventory.FIELDS), "unreviewed V1 argument set")
    _require_sync(opts)
    tp, pp, dp = (opts[name + "_parallel_size"] for name in ("tensor", "pipeline", "data"))
    resources = job["resources"]
    if "partition" in job:
        part = job["partition"]
        require(
            type(part) is dict
            and type(part.get("replica")) is int
            and type(part.get("replicas")) is int
            and 0 <= part["replica"] < part["replicas"]
            and part == _partitions(job, part["replicas"])[part["replica"]]
            and all(type(i) is int for i in part["resources"])
            and os.getenv("ASCEND_VISIBLE_DEVICES") == job["physical"]
            and os.getenv("ASCEND_RT_VISIBLE_DEVICES") == job["visible"],
            "unbound external DP partition",
        )
        resources = part["resources"]
    require(
        all(type(n) is int and n > 0 for n in (tp, pp, dp))
        and tp * pp * dp == len(resources)
        and opts["model"] == opts["tokenizer"]
        and opts["trust_remote_code"] is False
        and opts["distributed_executor_backend"] == "mp"
        and opts["language_model_only"] is True
        and opts["generation_config"] == "vllm"
        and opts["disable_log_stats"] is True
        and opts["async_scheduling"] is False,
        "unapproved V1 policy or rank count",
    )


def observed(engine, options):
    cfg = engine.vllm_config
    pc, s, c, m = cfg.parallel_config, cfg.scheduler_config, cfg.cache_config, cfg.model_config
    spec = cfg.speculative_config
    # ModelConfig.language_model_only is an InitVar. Only the multimodal config
    # retains the effective flag, independently of any per-prompt limits.
    mm = getattr(m, "multimodal_config", None)
    require(getattr(engine, "log_stats", None) is False, "effective V1 log stats changed")
    require(
        getattr(pc, "distributed_executor_backend", None) == "mp"
        and getattr(mm, "language_model_only", None) is True
        and getattr(m, "generation_config", None) == "vllm"
        # vLLM still applies explicit overrides after selecting its own defaults.
        and getattr(m, "override_generation_config", None) == {},
        "effective V1 backend, language mode or generation defaults changed",
    )
    actual = dict(
        model=str(m.model),
        tokenizer=str(m.tokenizer),
        trust_remote_code=m.trust_remote_code,
        dtype=str(m.dtype).removeprefix("torch."),
        tensor_parallel_size=pc.tensor_parallel_size,
        pipeline_parallel_size=pc.pipeline_parallel_size,
        data_parallel_size=pc.data_parallel_size,
        distributed_executor_backend=pc.distributed_executor_backend,
        language_model_only=mm.language_model_only,
        generation_config=m.generation_config,
        disable_log_stats=not engine.log_stats,
        max_model_len=m.max_model_len,
        max_num_seqs=s.max_num_seqs,
        max_num_batched_tokens=s.max_num_batched_tokens,
        long_prefill_token_threshold=s.long_prefill_token_threshold,
        kv_cache_memory_bytes=c.kv_cache_memory_bytes,
        enforce_eager=m.enforce_eager,
        enable_prefix_caching=c.enable_prefix_caching,
        enable_chunked_prefill=s.enable_chunked_prefill,
        async_scheduling=s.async_scheduling,
        speculative_config=dict(
            method=spec.method, num_speculative_tokens=spec.num_speculative_tokens
        )
        if spec is not None
        else None,
    )
    require(digest(actual) == digest(options), "effective V1 config drift")
    policy = rank_probe.execution_policy(cfg)
    return dict(settings=actual, graph_mode=policy["graph_mode"], policy=policy)


def _validate_core(engine, policy):
    """The reviewed DP topology uses separate synchronous DP1 cores, never DP balancing."""
    core = engine.engine_core.engine_core
    scheduler = core.scheduler
    cfg = engine.vllm_config
    requested = cfg.scheduler_config
    actual = scheduler.scheduler_config
    require(
        cfg.parallel_config.data_parallel_size == 1
        and core._should_throttle_prefills() is False
        and type(scheduler.max_num_scheduled_tokens) is int
        and scheduler.max_num_scheduled_tokens == policy["scheduled_tokens"]
        and actual.async_scheduling is False
        and actual.enable_chunked_prefill is requested.enable_chunked_prefill
        and type(actual.long_prefill_token_threshold) is int
        and actual.long_prefill_token_threshold == requested.long_prefill_token_threshold
        and actual.max_num_batched_tokens == requested.max_num_batched_tokens
        and scheduler.max_num_running_reqs == cfg.scheduler_config.max_num_seqs
        and scheduler.max_model_len == cfg.model_config.max_model_len
        and scheduler.need_mamba_block_aligned_split
        is (scheduler.has_mamba_layers and policy["mamba_cache_mode"] == "align"),
        "different V1 scheduler limits, prefill throttling or Mamba alignment",
    )


def _read_policies(engine):
    rows = engine.collective_rpc(
        rank_probe.inspect_policy, args=(rank_probe.code_pin(),), timeout=30
    )
    return sorted(rows, key=lambda row: row["where"]["rank"])


def _review_runtime(engine, image, snapshot):
    """Read the actual V1 implementation and all local ranks once before the first request."""
    cfg = engine.vllm_config
    core = engine.engine_core.engine_core
    policy = rank_probe.execution_policy(cfg, strict=True)
    require(snapshot["policy"] == policy, "frontend policy changed before worker inspection")
    for key, method in (
        ("v1_core", core._should_throttle_prefills),
        ("v1_scheduler", core.scheduler.schedule),
    ):
        require(
            hashlib.sha256(Path(inspect.getfile(method)).read_bytes()).hexdigest()
            == image["sources"][key],
            "unreviewed active V1 scheduler implementation",
        )
    _validate_core(engine, policy)
    rows = _read_policies(engine)
    expected = rank_probe._effective(engine)
    count = expected["tp"] * expected["pp"]
    require(
        len(rows) == count
        and {r["where"]["rank"] for r in rows} == set(range(count))
        and {r["where"]["device"] for r in rows} == set(range(count))
        and {(r["where"]["stage"], r["where"]["lane"]) for r in rows}
        == {(s, t) for s in range(expected["pp"]) for t in range(expected["tp"])}
        and all(
            all(
                type(r["where"][key]) is int
                for key in ("rank", "world", "device", "stage", "lane", "replica")
            )
            and r["where"]["world"] == count
            and type(r["pid"]) is int
            and r["pid"] > 0
            and r["where"]["replica"] == 0
            and digest(r["policy"]) == digest(policy)
            and digest(r["settings"]) == digest(expected)
            and r["source"] == image["worker_pins"]
            for r in rows
        ),
        "missing or mismatched startup worker policy",
    )
    return digest(rows)


def _reply(item):
    return SimpleNamespace(
        request_id=item.request_id,
        prompt_token_ids=list(item.prompt_token_ids),
        num_cached_tokens=item.num_cached_tokens,
        finished=item.finished,
        outputs=[
            SimpleNamespace(
                index=x.index,
                text=x.text,
                token_ids=list(x.token_ids),
                finish_reason=x.finish_reason,
                stop_reason=x.stop_reason,
            )
            for x in item.outputs
        ],
    )


def _dispatch(engine, sampler, method, args, kw):
    if method == "inspect":
        return observed(engine, args[0])
    if method == "step":
        return [_reply(x) for x in engine.step()]
    if method == "pipeline_step":
        rows, event = pipeline.step(engine)
        return [_reply(x) for x in rows], event
    if method == "add_request":
        rid, prompt, params = args
        requested = vars(params).copy()
        require(requested.pop("output_kind") == "CUMULATIVE", "not cumulative output")
        actual = sampler(**requested)
        require(
            actual.output_kind.name == "CUMULATIVE"
            and all(
                getattr(actual, k) == v or (k == "stop" and not v and not actual.stop)
                for k, v in requested.items()
            ),
            "sampling changed",
        )
        return engine.add_request(rid, prompt, actual)
    if method in ("encode", "decode", "apply_chat_template"):
        return getattr(engine.get_tokenizer(), method)(*args, **kw)
    require(
        method
        in ("has_unfinished_requests", "abort_request", "reset_prefix_cache", "collective_rpc"),
        "unknown engine operation",
    )
    return getattr(engine, method)(*args, **kw)


def _child(pipe, job):
    engine = None
    try:
        # Keep framework, streams, HCCL groups and profiling hooks out of the parent.
        os.setsid()
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            VLLM_ENABLE_V1_MULTIPROCESSING="0",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            VLLM_USE_V2_MODEL_RUNNER="0",
        )
        require(
            job["expires_unix_ns"] > time.time_ns() and job["scope"] == "ascend",
            "expired execution window",
        )
        _require_launch(job)
        if "partition" in job:
            # Only the spawned child narrows visibility. All worker processes
            # will inherit this mask before importing the device backend.
            require(sys.modules.get("torch_npu") is None, "device backend already loaded")
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = job["partition"]["visible"]
        image = audit_image("/", job["release"])
        require(
            image == job["image"] and sys.version.split()[0] == image["versions"]["python"],
            "different child image",
        )
        _require_visibility(job)
        from vllm.v1.engine.llm_engine import LLMEngine
        from vllm.engine.arg_utils import EngineArgs
        from vllm import SamplingParams

        _require_visibility(job)

        for key, cls in (("engine", LLMEngine), ("args", EngineArgs)):
            require(
                hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                == image["sources"][key],
                "foreign engine source",
            )
        # EngineArgs may normalize nested speculative options. Never pass the
        # approved MTP reference to framework code by alias.
        args = EngineArgs(**deepcopy(job["options"]))
        _require_visibility(job)
        requested = {k: getattr(args, k) for k in inventory.FIELDS}
        _require_sync(requested)
        require(
            digest(requested) == digest(job["options"])
            and getattr(args, "override_generation_config", None) == {},
            "V1 constructor changed approved arguments",
        )
        engine = LLMEngine.from_engine_args(args, enable_multiprocessing=False)
        snap = observed(engine, job["options"])
        policy_pin = None
        if job["release"] == "0.30.0":
            policy_pin = _review_runtime(engine, image, snap)
        if "partition" in job and job["options"]["pipeline_parallel_size"] > 1:
            pipeline.validate(engine, job["options"]["pipeline_parallel_size"])
        tok = engine.get_tokenizer()
        require(tok.eos_token_id in job["stops"], "incompatible EOS")
        ready = dict(
            pid=os.getpid(),
            observed=snap,
            eos=tok.eos_token_id,
            template_sha256=digest(tok.chat_template),
        )
        if policy_pin is not None:
            ready["rank_policy_sha256"] = policy_pin
        _require_visibility(job)
        if "partition" in job:
            ready["partition"] = job["partition"]
        pipe.send((True, ready))
        while True:
            method, args, kw = pipe.recv()
            _require_visibility(job)
            if method == "close":
                break
            require(job["expires_unix_ns"] > time.time_ns(), "lease expired")
            reply = _dispatch(engine, SamplingParams, method, args, kw)
            if method == "inspect" and policy_pin is not None:
                _validate_core(engine, reply["policy"])
            _require_visibility(job)
            pipe.send((True, reply))
        require(not engine.has_unfinished_requests(), "nonempty queue at shutdown")
        if policy_pin is not None:
            # Outside the timed path. A changed or missing worker invalidates the run.
            _validate_core(engine, snap["policy"])
            require(
                observed(engine, job["options"]) == snap
                and digest(_read_policies(engine)) == policy_pin,
                "engine or rank policy changed before shutdown",
            )
        closing, engine = engine, None
        closing.engine_core.shutdown(timeout=job["shutdown_s"])
        pipe.send((True, True))
    except BaseException as exc:
        try:
            pipe.send((False, type(exc).__name__))
        except (BrokenPipeError, OSError):
            pass
    finally:
        if engine is not None:
            engine.engine_core.shutdown(timeout=job["shutdown_s"])
        pipe.close()


def _group_exited(pid):
    # The leader creates a private session with setsid(). Never signal other processes.
    if not hasattr(os, "killpg"):
        return sys.platform != "linux" or os.name == "nt"
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


class Engine:
    """One local control pipe, bounded startup and per-call deadlines, no network listener."""

    def __init__(self, meter, job, timeout_s):
        self.meter, self.job, self.timeout = meter, deepcopy(job), timeout_s
        self._partition_pin = digest(job.get("partition"))
        self.stop_ids = tuple(job["stops"])
        self.proc = self.pipe = self.ready = None
        self.closed = False

    def _recv(self, seconds):
        remaining = (self.job["expires_unix_ns"] - time.time_ns()) / 1e9
        if not self.pipe.poll(max(0, min(seconds, remaining))):
            raise TimeoutError("engine response deadline")
        ok, reply = self.pipe.recv()
        if not ok:
            raise RuntimeError("engine child failure: " + reply)
        return reply

    def launch(self):
        grant = self.meter.grant
        require(
            sys.platform == "linux"
            and self.meter.active
            and self.proc is None
            and not self.closed
            and self.job["scope"] == grant["scope"] == "ascend"
            and grant["expires_unix_ns"] == self.job["expires_unix_ns"]
            and self.job["resources"] == grant["resources"]
            and self.job["visible"] == os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
            and self.job["physical"] == os.environ.get("ASCEND_VISIBLE_DEVICES"),
            "missing active scheduler ownership or different visibility",
        )
        self.meter.guard()
        _require_launch(self.job)
        require(digest(self.job.get("partition")) == self._partition_pin, "changed DP partition")
        ctx = multiprocessing.get_context("spawn")
        self.pipe, remote = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(remote, self.job))
        try:
            self.proc.start()
            remote.close()
            self.ready = self._recv(self.timeout)
            require(self.ready["pid"] == self.proc.pid, "different engine process")
            self._verify_partition()
            return self
        except BaseException:
            remote.close()
            self._stop()
            raise

    def _stop(self):
        if self.pipe:
            self.pipe.close()
        if self.proc and self.proc.pid:
            self.proc.join(1)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(5)
        self.closed = True

    def close(self):
        if self.closed or not self.ready:
            self._stop()
            return False
        try:
            self.pipe.send(("close", (), {}))
            ok = self._recv(self.job["shutdown_s"])
            self.proc.join(self.job["shutdown_s"])
            return ok is True and self.proc.exitcode == 0 and _group_exited(self.proc.pid)
        finally:
            self._stop()

    def _call(self, op, *args, **kw):
        require(not self.closed and self.ready and self.proc.is_alive(), "engine no longer live")
        self.meter.guard()
        try:
            self.pipe.send((op, args, kw))
            return self._recv(self.timeout)
        except BaseException:
            self._stop()
            raise

    def _verify_partition(self):
        require(
            digest(self.ready.get("partition")) == self._partition_pin,
            "different engine partition",
        )

    def verify(self):
        require(
            self._call("inspect", self.job["options"]) == self.ready["observed"],
            "live engine settings changed",
        )
        self._verify_partition()
        return self.ready

    @staticmethod
    def sampling_factory(**kw):
        return SimpleNamespace(**dict({"stop": None, "output_kind": "CUMULATIVE"}, **kw))

    def encode(self, *a, **k):
        return self._call("encode", *a, **k)

    def decode(self, *a, **k):
        return self._call("decode", *a, **k)

    def apply_chat_template(self, *a, **k):
        return self._call("apply_chat_template", *a, **k)

    def add_request(self, *a, **k):
        return self._call("add_request", *a, **k)

    def abort_request(self, ids):
        return self._call("abort_request", [ids] if isinstance(ids, str) else ids)

    def step(self):
        if "partition" in self.job and self.job["options"]["pipeline_parallel_size"] > 1:
            rows, self.last_pipeline = self._call("pipeline_step")
            return rows
        return self._call("step")

    def collective_rpc(self, *a, **k):
        return self._call("collective_rpc", *a, **k)

    def has_unfinished_requests(self):
        return self._call("has_unfinished_requests")

    def reset_prefix_cache(self):
        return self._call("reset_prefix_cache")
