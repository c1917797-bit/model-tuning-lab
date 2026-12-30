"""In-worker vLLM probe. Import is inert. All device access stays inside live worker RPCs."""

from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import uuid

_ATTR = "_mst_switch_rank_probe_v1"


def _check(value, error):
    if not value:
        raise ValueError(error)


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _file(cls):
    return hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()


def code_pin():
    path = Path(__file__)
    data = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def clock_domain():
    """Workers must be in the same Linux boot and monotonic time namespace."""
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    try:
        namespace = os.readlink("/proc/self/ns/time")
    except FileNotFoundError:
        # Older kernels have a single monotonic time domain per boot.
        version = tuple(int(x) for x in os.uname().release.split(".")[:2])
        _check(
            version < (5, 6) and not Path("/proc/self/timens_offsets").exists(),
            "missing time namespace",
        )
        namespace = "kernel"
    info = time.get_clock_info("perf_counter")
    _check(info.monotonic and not info.adjustable and boot and namespace, "unknown worker clock")
    return _digest([boot, namespace, info.implementation])


def identity(worker):
    from vllm.distributed.parallel_state import (
        get_dp_group,
        get_pp_group,
        get_tp_group,
        get_world_group,
    )

    device = worker.device
    _check(
        device.type == "npu" and type(device.index) is int and device.index >= 0,
        "missing worker device",
    )
    groups = [get_dp_group(), get_pp_group(), get_tp_group()]
    dp, pp, tp = [g.rank_in_group for g in groups]
    world = get_world_group()
    rank = world.rank_in_group
    _check(
        world.world_size == groups[0].world_size * groups[1].world_size * groups[2].world_size
        and rank == worker.rank,
        "different physical rank or unaccounted parallel dimensions",
    )
    return dict(
        rank=rank, replica=dp, stage=pp, lane=tp, device=device.index, world=world.world_size
    )


def _memory(worker):
    import torch

    # Read the high water mark for the whole isolated process, including model load.
    return torch.npu.max_memory_reserved(worker.device)


def cache_bytes(gib):
    _check(
        type(gib) in (float, int) and 0 < gib < 1024 and int(gib * (1 << 30)) > 0,
        "invalid KV cache size",
    )
    return int(gib * (1 << 30))


def execution_policy(cfg, *, strict=False):
    """Keep actual compilation and scheduling choices distinct from requested knobs."""
    cache, scheduler = cfg.cache_config, cfg.scheduler_config
    eager = cfg.model_config.enforce_eager
    graph = cfg.compilation_config.cudagraph_mode
    mode = getattr(graph, "name", str(graph).split(".")[-1])
    _check(
        type(eager) is bool
        and mode in ("NONE", "FULL", "PIECEWISE", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
        and (mode == "NONE") == eager,
        "effective graph mode changed",
    )
    memory = getattr(cache, "kv_cache_memory_bytes", None)
    mamba = getattr(cache, "mamba_cache_mode", None)
    _check(
        type(memory) is int
        and 0 < memory < (1024 << 30)
        and type(cache.enable_prefix_caching) is bool
        and (mamba in ("none", "align", "all") or (not strict and mamba is None))
        and (cache.enable_prefix_caching or mamba in ("none", None)),
        "invalid KV memory or incompatible Mamba cache mode",
    )
    limit = getattr(scheduler, "max_num_scheduled_tokens", None)
    budget = scheduler.max_num_batched_tokens
    _check(
        (not strict or hasattr(scheduler, "max_num_scheduled_tokens"))
        and type(budget) is int
        and budget > 0
        and (limit is None or (type(limit) is int and limit == budget)),
        "effective token budget changed",
    )
    return dict(
        graph_mode=mode,
        kv_cache_memory_bytes=memory,
        mamba_cache_mode=mamba,
        scheduled_tokens=budget if limit is None else limit,
    )


def expected_settings(cfg):
    """Project a reviewed configuration onto the settings visible to each worker."""
    keys = (
        "tp",
        "pp",
        "dp",
        "max_num_seqs",
        "max_num_batched_tokens",
        "max_model_len",
        "prefix_cache",
        "mtp",
    )
    chunked = cfg.get("chunked_prefill", True)
    _check(
        type(chunked) is bool
        and all(k in cfg for k in keys)
        and type(cfg.get("graph")) is int
        and cfg["graph"] in (0, 1),
        "incomplete or ambiguous rank settings",
    )
    settings = {k: cfg[k] for k in keys}
    settings["graph"] = cfg["graph"]
    settings["kv_cache_memory_bytes"] = cache_bytes(cfg.get("kv_cache_gib"))
    settings["chunked_prefill"] = chunked
    if chunked:
        threshold = cfg.get("prefill_chunk")
        _check(
            type(threshold) is int
            and type(cfg["max_model_len"]) is int
            and 0 < threshold <= cfg["max_model_len"],
            "invalid rank prefill chunk threshold",
        )
        settings["prefill_chunk"] = threshold
    return settings


def _effective(worker):
    cfg = worker.vllm_config
    pc, sched = cfg.parallel_config, cfg.scheduler_config
    draft = cfg.speculative_config
    chunked = getattr(sched, "enable_chunked_prefill", None)
    threshold = getattr(sched, "long_prefill_token_threshold", None)
    _check(
        sched.async_scheduling is False and type(chunked) is bool,
        "need the verified synchronous v1 scheduler",
    )
    # The engine sends exactly zero when disabled, even with a nonzero search setting.
    _check(
        type(threshold) is int and (chunked or threshold == 0),
        "missing or inconsistent worker prefill chunk threshold",
    )
    policy = execution_policy(cfg)
    live = dict(
        graph=int(policy["graph_mode"] != "NONE"),
        kv_cache_gib=policy["kv_cache_memory_bytes"] / (1 << 30),
        tp=pc.tensor_parallel_size,
        pp=pc.pipeline_parallel_size,
        dp=pc.data_parallel_size,
        max_num_seqs=sched.max_num_seqs,
        max_num_batched_tokens=sched.max_num_batched_tokens,
        max_model_len=cfg.model_config.max_model_len,
        prefix_cache=int(cfg.cache_config.enable_prefix_caching),
        mtp=draft.num_speculative_tokens if draft is not None else 0,
        chunked_prefill=chunked,
        prefill_chunk=threshold,
    )
    return expected_settings(live)


def inspect_policy(worker, expected_probe):
    """One startup RPC before requests. The parent checks rank coverage and frontend parity."""
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    _check(code_pin() == expected_probe, "worker policy probe source drift")
    return dict(
        where=identity(worker),
        pid=os.getpid(),
        policy=execution_policy(worker.vllm_config, strict=True),
        settings=_effective(worker),
        source=dict(worker=_file(type(worker)), runner=_file(type(worker.model_runner))),
    )


def _scheduler(schedule):
    """Freeze scheduler inputs before the runner can mutate cache or draft fields."""
    new = {}
    counts = dict(schedule.num_scheduled_tokens)
    drafts = schedule.scheduled_spec_decode_tokens
    _check(
        sum(counts.values()) == schedule.total_num_scheduled_tokens
        and set(drafts) <= counts.keys()
        and all(type(n) is int and n > 0 for n in counts.values()),
        "invalid scheduler counts",
    )
    for req in schedule.scheduled_new_reqs:
        ids = req.prompt_token_ids
        _check(
            req.req_id in counts
            and req.req_id not in new
            and req.num_computed_tokens == 0
            and ids
            and all(type(i) is int and i >= 0 for i in ids),
            "unsupported cached, duplicate or unbound prompt",
        )
        new[req.req_id] = [len(ids), _digest(list(ids))]
    return dict(new=new, counts=counts, drafts={k: len(v) for k, v in drafts.items()})


def _sample(out):
    """Keep synchronous counts only. Never force a device tensor or deferred result."""
    if out is None:
        return None
    _check(hasattr(out, "sampled_token_ids"), "unknown or deferred runner output")
    ids, values = out.req_ids, out.sampled_token_ids
    _check(
        isinstance(values, (tuple, list))
        and len(ids) == len(values) == len(set(ids))
        and all(
            isinstance(row, (tuple, list))
            and all(type(token) is int and token >= 0 for token in row)
            for row in values
        ),
        "unknown runner output",
    )
    return {key: len(values[i]) for i, key in enumerate(ids)}


class _Recorder:
    def __init__(self, worker, contract, factory):
        self.contract = contract
        self.owner = worker
        self.runner = worker.model_runner
        self.where = identity(worker)
        self.sid = contract["sample_sha256"]
        _check(code_pin() == contract["probe_sha256"], "worker probe source drift")
        self.coords = {k: self.where[k] for k in ("rank", "replica", "stage", "lane")}
        self.clock = clock_domain()
        self.effective = _effective(worker)
        sources = dict(worker=_file(type(worker)), runner=_file(type(worker.model_runner)))
        _check(sources == contract["worker_pins"], "unreviewed rank source")
        _check(self.clock == contract["clock_sha256"], "rank and frontend clocks differ")
        _check(
            self.where["world"] == contract["devices"]
            and _digest(expected_settings(contract["settings"])) == _digest(self.effective),
            "effective rank settings drift",
        )
        self.base = dict(
            policy=execution_policy(worker.vllm_config),
            pid=os.getpid(),
            clock=self.clock,
            where=self.where,
            source=sources,
            settings=self.effective,
            model_class=type(worker.model_runner).__qualname__,
            contract=_digest(contract),
        )
        self.activation = _digest([self.base, uuid.uuid4().hex])
        self.rows, self.pending = [], None
        self.busy, self.dirty = False, False
        self.hooks = {}
        self.plugin = factory(worker) if factory is not None else None
        _check(
            self.plugin is None or self.plugin.active_sha256() is None,
            "worker already has a treatment",
        )
        self.index = 0

    def _invoke(self, fn, name, args, kwargs):
        _check(not self.busy and not self.dirty, "concurrent or failed worker step")
        start = time.perf_counter_ns()
        self.busy = True
        try:
            if name == "execute_model":
                _check(self.pending is None, "next step before sampling")
                inp = args[0] if args else kwargs.get("scheduler_output")
                row = _scheduler(inp)
                row["start_ns"] = start
            else:
                row = self.pending
                _check(row is not None, "sample without scheduler input")
            out = fn(*args, **kwargs)
            end = time.perf_counter_ns()
            if row["counts"]:
                if name == "execute_model" and out is None and "sample_tokens" in self.hooks:
                    self.pending = row
                else:
                    self.pending = None
                    row.update(end_ns=end, sampled=_sample(out))
                    self.rows.append(row)
            return out
        except BaseException:
            self.dirty = True
            raise
        finally:
            self.busy = False

    def _wrap(self, name):
        fn = getattr(self.owner, name)
        _check(name not in vars(self.owner) and callable(fn), "worker already wrapped")
        _check(
            _file(inspect.unwrap(fn)) == self.contract["worker_pins"]["worker"],
            "worker entry outside reviewed source",
        )

        @wraps(fn)
        def record(*args, **kwargs):
            return self._invoke(fn, name, args, kwargs)

        setattr(self.owner, name, record)
        self.hooks[name] = (fn, record)

    def install(self):
        self._wrap("execute_model")
        if callable(getattr(self.owner, "sample_tokens", None)):
            self._wrap("sample_tokens")

    def snapshot(self):
        _check(
            all(getattr(self.owner, name) is new for name, (_, new) in self.hooks.items())
            and self.owner.model_runner is self.runner
            and self.effective == _effective(self.owner)
            and self.base["policy"] == execution_policy(self.owner.vllm_config)
            and self.where == identity(self.owner),
            "worker or probe changed",
        )
        active = None if self.plugin is None else self.plugin.active_sha256()
        return dict(
            **self.coords,
            sample_sha256=self.sid,
            activation_sha256=self.activation,
            arm_sha256=self.contract["arm_sha256"],
            settings_sha256=self.contract["settings_sha256"],
            state_sha256=_digest([self.base, active]),
            patch_sha256=active,
            quiescent=not self.busy and self.pending is None and not self.dirty,
        )

    def read(self, index):
        _check(self.snapshot()["quiescent"] and self.index == index, "invalid worker read")
        out = dict(rows=self.rows, index=index, activation=self.activation, **self.coords)
        self.rows = []
        self.index += 1
        return out

    def release(self, abort=False):
        clean = True
        try:
            if self.plugin is not None and self.plugin.active_sha256() is not None:
                self.plugin.disable()
            if not abort:
                live = self.snapshot()
                _check(
                    live["patch_sha256"] is None and live["quiescent"], "rank busy or patch leaked"
                )
                peak = _memory(self.owner)
                _check(type(peak) is int and peak > 0, "missing actual rank memory peak")
        finally:
            for name, (old, hook) in reversed(self.hooks.items()):
                if vars(self.owner).get(name) is hook:
                    delattr(self.owner, name)
                clean = clean and getattr(self.owner, name) == old
            if vars(self.owner).get(_ATTR) is self:
                delattr(self.owner, _ATTR)
            _check(clean, "probe rollback failed")
        if not abort:
            return dict(
                sample_sha256=self.sid,
                activation_sha256=self.activation,
                rank=self.where["rank"],
                released=True,
                peak_bytes=peak,
                release_sha256=_digest([self.activation, time.perf_counter_ns(), peak, live]),
            )


def dispatch(worker, op, sample, args):
    """Only finite probe operations are dispatched. Select one logical rank for mutations."""
    # v1 forwards WorkerWrapperBase.execute_model to its owned NPUWorker.
    # Observe the actual worker. Never shadow the wrapper's multimodal cache.
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    rec = vars(worker).get(_ATTR)
    if op == "attach":
        contract, factory = args
        _check(
            _QUALITY not in vars(worker) and "_mst_switch_rank_profiler_v1" not in vars(worker),
            "worker already in quality or profiling mode",
        )
        _check(
            rec is None and sample == contract["sample_sha256"], "duplicate probe or stale sample"
        )
        rec = _Recorder(worker, contract, factory)
        setattr(worker, _ATTR, rec)
        try:
            rec.install()
            return dict(where=rec.where, state=rec.snapshot(), base=rec.base)
        except BaseException:
            rec.release(abort=True)
            raise
    if op == "abort":
        if rec is not None and rec.sid == sample and rec.contract["session"] == args[0]:
            rec.release(abort=True)
        return None
    _check(rec is not None and rec.sid == sample, "missing probe or foreign sample")
    if op == "state":
        return rec.snapshot()
    if op == "read":
        return rec.read(*args)
    if op == "release":
        return rec.release()
    _check(op in ("enable", "disable"), "invalid probe command")
    if rec.where["rank"] == args[0]:
        _check(rec.plugin is not None and not rec.busy, "no reviewed worker patch")
        if op == "enable":
            rec.plugin.enable(args[1])
        else:
            rec.plugin.disable()
    return rec.snapshot()


_QUALITY = "_mst_switch_quality_patch_v1"


def inspect_rank(worker, sample, session, action, factory=None, pin=None):
    """Observe a non-benchmark arm without retaining scheduler rows or overriding its cache."""
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    _check(
        _ATTR not in vars(worker)
        and (action == "disable" or "_mst_switch_rank_profiler_v1" not in vars(worker)),
        "fixed-batch or profiling observer still attached",
    )
    held = vars(worker).get(_QUALITY)
    if action == "disable":
        if held is not None:
            owner, plugin = held
            _check(owner == (sample, session), "foreign quality session")
            plugin.disable()
            _check(plugin.active_sha256() is None, "quality plugin rollback failed")
            delattr(worker, _QUALITY)
            held = None
    elif action == "enable":
        _check(held is None and callable(factory) and pin, "unbound quality patch")
        plugin = factory(worker)
        _check(plugin.active_sha256() is None, "quality patch already active")
        held = ((sample, session), plugin)
        setattr(worker, _QUALITY, held)
        plugin.enable(pin)
        _check(plugin.active_sha256() == pin, "quality patch not activated")
    else:
        _check(action == "inspect", "unknown observation")
    state = dict(
        **identity(worker),
        sample_sha256=sample,
        pid=os.getpid(),
        clock_sha256=clock_domain(),
        settings=_effective(worker),
        policy=execution_policy(worker.vllm_config),
        source=dict(worker=_file(type(worker)), runner=_file(type(worker.model_runner))),
        probe_sha256=code_pin(),
        patch_sha256=held[1].active_sha256() if held else None,
    )
    return dict(
        **state, state_sha256=_digest(state), activation_sha256=_digest([state, uuid.uuid4().hex])
    )
