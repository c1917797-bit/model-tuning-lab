"""Opt-in rank lifecycle for an already authorized, dedicated AsyncLLM."""

import asyncio
from concurrent.futures import TimeoutError as FutureTimeout
from copy import deepcopy
import os
import threading
import uuid

import switch_ascend_probe_worker as probe
import switch_concurrent_ranks as ranks
import switch_rewrite_engine as engine
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha


_OWNER = "_mst_switch_service_session_v1"


def _model_pin(cfg):
    model = cfg.model_config
    require(
        model.model
        and model.model == model.tokenizer
        and model.trust_remote_code is False
        and cfg.parallel_config.distributed_executor_backend == "mp",
        "unreviewed service backend, model or tokenizer",
    )
    return digest([str(model.model), str(model.tokenizer), str(model.dtype)])


def _pins():
    return [script_id("switch_concurrent_workers.py"), probe.code_pin()]


def _drop(worker, owner):
    marker = vars(worker).get(_OWNER)
    if marker is not None and marker[0] == owner:
        held = vars(worker).get(probe._QUALITY)
        if held is not None and held[0] == owner:
            probe.inspect_rank(worker, *owner, "disable")
        delattr(worker, _OWNER)


def _resident(worker, marker, owner):
    runner = worker.model_runner
    require(
        marker is not None
        and vars(worker).get(_OWNER) is marker
        and marker[0] == owner
        and marker[1] is runner
        and marker[2] is runner.model
        and worker.device.type == "npu",
        "changed service owner or loaded model",
    )
    params = list(runner.model.parameters())
    require(params and all(p.device == worker.device for p in params), "model not resident on rank")


def _snapshot(worker, action, contract, factory):
    """Finite per-worker RPC. Keep device objects and patch ownership in this process."""
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    owner = (contract["sample"], contract["session"])
    if action == "abort":
        _drop(worker, owner)
        return True
    require(
        action in ("attach", "activate", "state", "release")
        and contract["pins"] == _pins()
        and contract["model"] == _model_pin(worker.vllm_config)
        and contract["clock"] == probe.clock_domain()
        and not {
            "_mst_trace_binding_v1",
            "_mst_switch_state_trace_v1",
            "_mst_switch_rank_profiler_v1",
        }.intersection(vars(worker)),
        "different worker implementation, clock, model or mode",
    )
    runner = worker.model_runner
    marker = vars(worker).get(_OWNER)
    held = vars(worker).get(probe._QUALITY)
    patch = contract["patch"]
    if action == "attach":
        require(marker is None and held is None, "foreign service or treatment")
        marker = (owner, runner, runner.model)
        setattr(worker, _OWNER, marker)
    _resident(worker, marker, owner)
    if action in ("state", "release") and patch is not None:
        require(
            held is not None and held[0] == owner and held[1].active_sha256() == patch,
            "different service treatment",
        )
    else:
        require(held is None, "unexpected worker treatment")
    operation = "inspect"
    if action == "activate" and patch is not None:
        operation = "enable"
    if action == "release" and patch is not None:
        operation = "disable"
    row = probe.inspect_rank(worker, *owner, operation, factory, patch)
    if operation != "inspect":
        _resident(worker, marker, owner)
        require(contract["model"] == _model_pin(worker.vllm_config), "treatment changed model")
    peak = None
    if action == "release":
        require(probe._QUALITY not in vars(worker), "treatment still installed")
        peak = probe._memory(worker)
        require(type(peak) is int and peak > 0, "missing rank memory peak")
        delattr(worker, _OWNER)
    return dict(row=row, peak=peak)


class Workers:
    """One controller thread, one preloaded engine, one sample, no process management."""

    def __init__(
        self,
        engine_client,
        engine_loop,
        *,
        sample_sha256,
        arm,
        config,
        chunked_prefill,
        source,
        patch=None,
        patch_sha256=None,
    ):
        self._source = deepcopy(ranks.checked(source))
        require(
            bound_sha(sample_sha256)
            and type(chunked_prefill) is bool
            and all(type(config[k]) is int and config[k] > 0 for k in ("dp", "tp", "pp"))
            and config["dp"] == 1
            and config["prefix_cache"] == 0
            and type(arm["devices"]) is int
            and arm["devices"] == config["tp"] * config["pp"]
            and (
                (patch is None and patch_sha256 is None)
                or (callable(patch) and bound_sha(patch_sha256))
            ),
            "need a reviewed cold single-core service and bound treatment",
        )
        self._arm, self._config = deepcopy(arm), deepcopy(config)
        self._chunked, self._factory = chunked_prefill, patch
        self._client, self._loop = engine_client, engine_loop
        self._rpc = engine_client.collective_rpc
        self._core, self._processor = engine_client.engine_core, engine_client.output_processor
        self._pid, self._thread = os.getpid(), threading.current_thread()
        self._contract = dict(
            sample=sample_sha256,
            session=uuid.uuid4().hex,
            pins=_pins(),
            clock=probe.clock_domain(),
            model=_model_pin(engine_client.vllm_config),
            patch=patch_sha256,
        )
        self._pin = engine.settings(config, chunked_prefill)
        self._seen = {sample_sha256, digest(arm), self._pin}
        self._live = None
        self._stage = "new"

    def _idle(self):
        client = self._client
        require(
            client.output_processor is self._processor
            and client.engine_core is self._core
            and client.collective_rpc == self._rpc
            and client.is_running is True
            and client.errored is False
            and self._processor.has_unfinished_requests() is False
            and self._processor.get_num_unfinished_requests() == 0,
            "busy or changed service engine",
        )

    async def _invoke(self, action, deadline):
        self._idle()
        response = await self._rpc(
            _snapshot,
            args=(
                action,
                deepcopy(self._contract),
                self._factory if action == "activate" else None,
            ),
            timeout=ranks._remaining(deadline),
        )
        self._idle()
        return response

    def _call(self, action, deadline):
        require(
            type(deadline) is int
            and self._pid == os.getpid()
            and self._thread is threading.current_thread()
            and self._loop.is_running(),
            "need original control thread and running service loop",
        )
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        require(current is not self._loop, "cannot block the service loop")
        ranks._remaining(deadline)
        rpc = self._invoke(action, deadline)
        try:
            future = asyncio.run_coroutine_threadsafe(rpc, self._loop)
        except BaseException:
            rpc.close()
            raise
        try:
            records = future.result(timeout=ranks._remaining(deadline))
        except (FutureTimeout, TimeoutError) as exc:
            future.cancel()
            raise TimeoutError("service rank lifecycle deadline") from exc
        require(
            type(records) is list and len(records) == self._arm["devices"],
            "incomplete service ranks",
        )
        return records

    def _front(self):
        cfg = self._client.vllm_config
        require(
            _model_pin(cfg) == self._contract["model"]
            and _pins() == self._contract["pins"]
            and probe.clock_domain() == self._contract["clock"],
            "frontend identity changed",
        )
        return dict(
            clock_sha256=self._contract["clock"],
            settings=probe._effective(self._client),
            policy=probe.execution_policy(cfg, strict=self._source["version"] == "0.30.0"),
        )

    def _read(self, action, deadline):
        front = self._front()
        records = self._call(action, deadline)
        require(
            digest(self._front()) == digest(front)
            and all(
                type(r) is dict and type(r.get("row")) is dict and type(r["row"].get("rank")) is int
                for r in records
            ),
            "invalid service response or frontend drift",
        )
        records.sort(key=lambda r: r["row"]["rank"])
        rows = [r["row"] for r in records]
        require({r["device"] for r in rows} == set(range(len(rows))), "different visible devices")
        if action == "attach":
            self._live = dict(
                arm=self._arm,
                config=self._config,
                chunked_prefill=self._chunked,
                sample_sha256=self._contract["sample"],
                measurement_purpose="benchmark",
                quiescent=True,
                released=False,
                prefix_cache=False,
                profiling=False,
                apply_chat_template=False,
                add_special_tokens=False,
                ranks=[
                    dict(
                        **{k: r[k] for k in ranks._COORDS},
                        before_sha256=r["state_sha256"],
                        arm_sha256=digest(self._arm),
                        sample_sha256=self._contract["sample"],
                        settings_sha256=self._pin,
                        quiescent=True,
                    )
                    for r in rows
                ],
            )
        expected = self._contract["patch"] if action in ("activate", "state") else None
        ranks._check(dict(front, ranks=rows), self._live, self._source, expected, self._seen)
        ranks._remaining(deadline)
        return records

    def start(self, deadline_ns):
        require(self._stage == "new", "service activation already attempted")
        self._stage = "opening"
        try:
            self._read("attach", deadline_ns)
            records = self._read("activate", deadline_ns)
            live = self._live
            for entry, record in zip(live["ranks"], records):
                entry["activation_sha256"] = record["row"]["activation_sha256"]
            live["activation_sha256"] = digest(live)
            engine._launch(live, self._arm, self._contract["sample"], self._pin, set())
            self._seen.add(live["activation_sha256"])
            self._stage = "live"
            return deepcopy(live)
        except BaseException:
            self._failed(deadline_ns)
            raise

    def state(self, deadline_ns):
        require(self._stage == "live", "inactive service")
        try:
            self._read("state", deadline_ns)
            return deepcopy(self._live)
        except BaseException:
            self._failed(deadline_ns)
            raise

    def release(self, deadline_ns):
        require(self._stage == "live", "inactive service")
        try:
            records = self._read("release", deadline_ns)
            end = dict(
                sample_sha256=self._contract["sample"],
                activation_sha256=self._live["activation_sha256"],
                quiescent=True,
                released=True,
                ranks=[],
            )
            for opened, record in zip(self._live["ranks"], records):
                row = record["row"]
                end["ranks"].append(
                    dict(
                        rank=row["rank"],
                        activation_sha256=opened["activation_sha256"],
                        after_sha256=row["state_sha256"],
                        release_sha256=digest([opened, record]),
                        peak_bytes=record["peak"],
                        released=True,
                    )
                )
            engine._exit(self._live, end, self._seen)
            self._stage = "closed"
            return end
        except BaseException:
            self._failed(deadline_ns)
            raise

    def _failed(self, deadline):
        self._stage = "failed"
        try:
            self.abort(deadline)
        except Exception:
            # The supervisor must retry abort under its cleanup deadline or
            # quarantine the instance. Never manufacture a release after failure.
            pass

    def abort(self, deadline_ns):
        if self._stage not in ("new", "closed"):
            self._stage = "failed"
            require(all(r is True for r in self._call("abort", deadline_ns)), "rank cleanup failed")
        self._stage = "closed"
