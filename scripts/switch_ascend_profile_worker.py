"""Authorized vLLM profiling on a private engine. Importing does not load device runtime."""

import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def code_sha256():
    if Path(__file__).is_file():
        source = Path(__file__).read_bytes()
    else:
        source = __loader__.get_data(__file__)
    return hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()


_ATTR = "_mst_switch_rank_profiler_v1"


def _clock():
    """Only colocated processes with the same Linux kernel boot may compare realtime."""
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    require(uuid.UUID(boot).int != 0, "missing boot identity")
    return digest([boot, time.get_clock_info("time").implementation, "realtime-ns"])


def _backend():
    # Loaded on the authorized worker only. No global NPU import or availability check.
    import torch
    from torch_npu import profiler

    return torch.npu, profiler


def _start(folder, profiler):
    options = dict(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=profiler.tensorboard_trace_handler(
            str(folder), analyse_flag=True, async_mode=False
        ),
    )
    if hasattr(profiler, "_ExperimentalConfig"):
        options["experimental_config"] = profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            aic_metrics=profiler.AiCMetrics.PipeUtilization,
        )
    return profiler.profile(**options)


def _identity(worker):
    from switch_ascend_probe_worker import identity

    return identity(worker)


class _Local:
    """Instance-local vLLM runner hook in one worker process. No framework file changes."""

    chunk_plan = None

    def __init__(self, worker, binding):
        from switch_ascend_probe_worker import (
            _effective,
            _file,
            code_pin,
            execution_policy,
            expected_settings,
        )

        self.w = worker
        self.settings = _effective(worker)
        self.policy = execution_policy(worker.vllm_config)
        self.rank = _identity(worker)
        self.run = binding["run_id"]
        self.target = worker.model_runner
        require(
            binding["worker_pins"]
            == dict(worker=_file(type(worker)), runner=_file(type(self.target)))
            and code_pin() == binding["probe_sha256"],
            "unreviewed worker or runner source",
        )
        self.original = self.target.execute_model
        self.sample_original = getattr(self.target, "sample_tokens", None)
        self.sample_wrapper = None
        require(
            _clock() == binding["clock_sha256"]
            and code_sha256() == binding["code_sha256"]
            and self.rank["world"] == binding["world"]
            and digest(expected_settings(binding["settings"])) == digest(self.settings)
            and "execute_model" not in vars(self.target),
            "different worker host, code, group or existing hook",
        )
        self.prompts = binding["prompts"]
        self.bind_order = "allocation_sha256" in binding
        if "chunk_plan" in binding:
            import switch_profile_chunks as chunks

            self.chunk_plan = binding["chunk_plan"]
            self.lengths = binding["lengths"]
            self.next_step = 0
            require(
                self.bind_order
                and chunks.code_pin() == binding["chunks_sha256"]
                and self.settings["pp"] == self.settings["dp"] == 1
                and self.settings["mtp"] == self.settings["prefix_cache"] == 0
                and self.settings["chunked_prefill"]
                and self.settings["prefill_chunk"] == self.chunk_plan["chunk"]
                and len(self.prompts) == len(self.lengths) > 0
                and all(type(n) is int and n > 1 for n in self.lengths),
                "unbound chunked profile worker or layout",
            )
        self.npu, self.profiler = _backend()
        self.activation = digest([binding, self.rank, self.policy, os.getpid(), uuid.uuid4().hex])
        self.shared = dict(
            run_id=self.run,
            rank=self.rank["rank"],
            activation_sha256=self.activation,
        )
        self.clock = binding["clock_sha256"]
        self.treatment = binding["treatment_sha256"]
        self.identity = binding["identity_sha256"]
        self.context = self.capture = None
        self.armed = self.window = None
        self.completed = []

    def _chunk_slots(self, out, frozen, index):
        """Freeze each physical offset and width before runner cache mutation."""
        import switch_profile_chunks as chunks

        fresh = frozen["new"]
        first = index in (0, self.chunk_plan["warmup"])
        cached = getattr(out, "scheduled_cached_reqs", None)
        require(
            bool(fresh) == first
            and not frozen["drafts"]
            and not getattr(out, "preempted_req_ids", None)
            and not getattr(cached, "resumed_req_ids", None),
            "unexpected admission, draft, preemption or resume",
        )
        if first:
            offsets = [req.num_computed_tokens for req in out.scheduled_new_reqs]
            require(
                [row[0] for row in fresh.values()] == self.lengths
                and not getattr(cached, "num_computed_tokens", None),
                "different initial profile lengths or cached slots",
            )
            self.requests = self.scheduled
        else:
            offsets = getattr(cached, "num_computed_tokens", None)
            require(
                self.scheduled == self.requests
                and getattr(cached, "resumed_req_ids", None) == set(),
                "different cached profile requests or unverified resume state",
            )
        require(
            isinstance(offsets, (list, tuple))
            and len(offsets) == len(self.lengths)
            and all(type(n) is int and n >= 0 for n in offsets),
            "missing or invalid profile positions",
        )
        observed = []
        for rid, length, offset in zip(self.scheduled, self.lengths, offsets):
            width = frozen["counts"][rid]
            prefill = min(width, max(0, length - offset))
            # The frontend independently confirms the actual cumulative reply.
            emitted = max(0, offset + width - length + 1)
            observed.append([offset, width, prefill, emitted])
        require(
            observed == chunks.frame(self.lengths, self.chunk_plan, index),
            "different chunked profile scheduler positions or widths",
        )
        return observed

    def install(self):
        def measured(*args, **kwargs):
            require(self.armed is not None and self.window is None, "unexpected model invocation")
            out = kwargs.get("scheduler_output", args[0] if args else None)
            from switch_ascend_probe_worker import _scheduler

            frozen = _scheduler(out)
            schedule = frozen["counts"]
            require(schedule, "empty scheduler dispatch")
            phase, index = self.armed
            fresh = frozen["new"]
            require(
                set(schedule) <= self.inputs.keys()
                and all(v[1] == self.inputs[k] for k, v in fresh.items()),
                "foreign profiling request or input",
            )
            if self.bind_order:
                # The count mapping is not an ordering contract. _scheduler freezes
                # new requests in scheduled_new_reqs order and rejects duplicate IDs.
                cached = getattr(getattr(out, "scheduled_cached_reqs", None), "req_ids", None)
                order = list(fresh) if fresh else cached
                require(
                    isinstance(order, (tuple, list))
                    and list(order) == list(self.inputs)
                    and set(schedule) == set(self.inputs)
                    and (not fresh or not cached)
                    and list(self.inputs.values()) == self.prompts,
                    "missing or reordered profiling requests",
                )
                self.scheduled = list(order)
            else:
                self.scheduled = sorted(schedule)
            slots = None
            if self.chunk_plan:
                slots = self._chunk_slots(out, frozen, index)
            elif phase == "prefill":
                require(
                    set(fresh) == set(schedule)
                    and all(schedule[k] == v[0] for k, v in fresh.items())
                    and all(v[1] in self.prompts for v in fresh.values()),
                    "mixed, chunked or unexpected profile prefill",
                )
                self.requests = set(fresh)
            elif phase == "decode":
                require(
                    not fresh and set(schedule) == self.requests, "different requests during decode"
                )
                require(
                    all(v == 1 + frozen["drafts"].get(k, 0) for k, v in schedule.items()),
                    "chunked prefill in decode",
                )
            self.npu.synchronize()
            mono = time.perf_counter_ns()
            start = time.time_ns()
            self.sample_pending = False
            result = self.original(*args, **kwargs)
            self.sample_pending = result is None and self.sample_wrapper is not None
            self.mono = mono
            self.window = dict(
                **self.shared,
                device=self.rank["device"],
                step=index,
                phase=phase,
                tokens=sum(schedule.values()),
                start_ns=start,
                end_ns=None,
                clock_sha256=self.clock,
            )
            if slots is not None:
                self.window["slots"] = slots
            if not self.sample_pending:
                self._end()
            return result

        def sampled(*args, **kwargs):
            require(self.window is not None and self.sample_pending, "unexpected sampling")
            result = self.sample_original(*args, **kwargs)
            self._end()
            self.sample_pending = False
            return result

        self.wrapper = measured
        self.target.execute_model = measured
        if callable(self.sample_original):
            require("sample_tokens" not in vars(self.target), "existing sample hook")
            self.sample_wrapper = sampled
            self.target.sample_tokens = sampled

    def _end(self):
        self.npu.synchronize()
        end = time.time_ns()
        elapsed = time.perf_counter_ns() - self.mono
        start = self.window["start_ns"]
        require(end > start and abs(end - start - elapsed) < 1_000_000, "profile clock jump")
        self.window["end_ns"] = end

    def state(self):
        from switch_ascend_probe_worker import _effective, execution_policy

        require(
            self.w.model_runner is self.target
            and self.target.execute_model is self.wrapper
            and (self.sample_wrapper is None or self.target.sample_tokens is self.sample_wrapper)
            and _identity(self.w) == self.rank
            and _effective(self.w) == self.settings
            and execution_policy(self.w.vllm_config) == self.policy
            and self.clock == _clock(),
            "worker or profile hook changed",
        )
        return dict(
            **self.shared,
            device=self.rank["device"],
            identity_sha256=self.identity,
            treatment_sha256=self.treatment,
            clock_sha256=self.clock,
            profiling=self.capture is not None,
        )

    def arm(self, phase, index, inputs):
        self.state()
        if self.chunk_plan:
            import switch_profile_chunks as chunks

            require(
                index == self.next_step and phase == chunks.phase(self.chunk_plan, index),
                "different worker profile phase or step",
            )
        require(
            self.armed is None
            and (phase == "warmup") == (self.capture is None)
            and (self.chunk_plan or phase in ("warmup", "prefill", "decode")),
            "invalid profiling phase",
        )
        self.armed, self.window = (phase, index), None
        self.inputs = inputs

    def read_window(self, index):
        require(
            self.armed is not None
            and self.armed[1] == index
            and self.window is not None
            and not self.sample_pending
            and self.window["step"] == index,
            "missing measured scheduler step",
        )
        self.armed = None
        if self.chunk_plan:
            self.next_step += 1
        if self.capture is not None:
            self.completed.append(self.window)
        return dict(self.window, scheduled=self.scheduled, replica=self.rank["replica"])

    def start_capture(self, folder):
        self.folder = Path(folder)
        require(
            self.context is None
            and not self.completed
            and self.folder.is_dir()
            and self.folder.absolute() == self.folder.resolve()
            and not any(self.folder.iterdir()),
            "expected empty private rank directory",
        )
        self.context = _start(self.folder, self.profiler)
        self.capture = self.context.__enter__()
        require(self.capture is not None, "profiler did not start")

    def capture_step(self):
        self.capture.step()

    def _stop(self):
        if self.context is not None:
            ctx = self.context
            self.capture = self.context = None
            ctx.__exit__(None, None, None)

    def stop_capture(self):
        self._stop()
        return dict(
            **self.shared,
            closed=True,
            csv_sha256=_raw_pin(self.folder),
            device=self.rank["device"],
            steps_sha256=digest(self.completed),
        )

    def release(self):
        try:
            self._stop()
        finally:
            if vars(self.target).get("execute_model") is self.wrapper:
                del self.target.execute_model
            if (
                self.sample_wrapper is not None
                and vars(self.target).get("sample_tokens") is self.sample_wrapper
            ):
                del self.target.sample_tokens
            require(
                self.target.execute_model == self.original
                and getattr(self.target, "sample_tokens", None) == self.sample_original,
                "worker hook rollback failed",
            )
        return dict(
            **self.shared,
            released=True,
            release_sha256=digest([self.activation, time.monotonic_ns(), "restored"]),
        )


def _raw_pin(folder):
    files = list(folder.rglob("*.csv"))
    for family in ("task_time", "kernel_details", "op_summary"):
        found = [p for p in files if p.name.lower().startswith(family)]
        if found:
            break
    require(len(found) == 1, "missing or ambiguous worker task CSV")
    path = found[0]
    require(
        path.resolve() == path.absolute()
        and path.is_file()
        and 0 < path.stat().st_size <= 512 * 1024**2,
        "linked, missing or oversized worker task CSV",
    )
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def dispatch(worker, run, rank, op, args):
    """Fixed RPC entry for vLLM collective_rpc. No commands, module names or code arguments."""
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    observed = _identity(worker)["rank"]
    if rank is not None and observed != rank:
        return None
    local = getattr(worker, _ATTR, None)
    if op == "install":
        from switch_ascend_probe_worker import _ATTR as timing, _QUALITY as quality

        require(
            timing not in vars(worker) and quality not in vars(worker), "another probe is active"
        )
        require(local is None and args[0]["run_id"] == run, "another capture is active")
        local = _Local(worker, args[0])
        setattr(worker, _ATTR, local)
        local.install()
        value = local.state()
    elif op == "cleanup" and local is None:
        value = None
    else:
        require(local is not None and local.run == run, "wrong profiling session")
        if op in ("release", "cleanup"):
            value = local.release()
            delattr(worker, _ATTR)
        else:
            actions = dict(
                state=local.state,
                arm=local.arm,
                read_window=local.read_window,
                start_capture=local.start_capture,
                capture_step=local.capture_step,
                stop_capture=local.stop_capture,
            )
            value = actions[op](*args)
    return dict(rank=observed, run_id=run, value=value)
