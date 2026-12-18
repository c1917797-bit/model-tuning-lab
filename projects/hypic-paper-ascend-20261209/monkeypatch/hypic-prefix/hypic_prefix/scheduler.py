"""vLLM 0.30 TP4 admission for one immutable, same-position text prefix."""

import hashlib
import json
import os
import re
import struct
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


PREFIX = 16384
PROMPT = 32768


def _matches(req, digest):
    ids = req.prompt_token_ids
    if (
        ids is None or len(ids) != PROMPT or req.num_tokens != PROMPT
        or req.num_prompt_tokens != PROMPT or req.num_preemptions
        or req.num_computed_tokens or req.num_output_placeholders
        or req.num_in_flight_tokens or req.num_stale_output_tokens
        or req.spec_token_ids or req.mm_features or req.lora_request is not None
        or req.prompt_embeds is not None or req.prompt_is_token_ids is not None
        or req.pooling_params is not None or req.sampling_params is None
        or req.sampling_params.prompt_logprobs is not None
        or req.cache_salt is not None or req.skip_reading_prefix_cache
        or req.kv_transfer_params is not None or req.ec_transfer_params is not None
        or req.resumable or req.session_id is not None or req.abort_immediately
    ):
        return False
    return hashlib.sha256(struct.pack("<16384I", *ids[:PREFIX])).hexdigest() == digest


def _supported(sched):
    parallel = sched.parallel_config
    return (
        parallel.tensor_parallel_size == 4 and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and sched.dcp_world_size == sched.pcp_world_size == 1
        and sched.scheduler_config.enable_chunked_prefill
        and sched.scheduler_config.async_scheduling
        and sched.scheduler_config.long_prefill_token_threshold != 1
        and min(sched.max_num_scheduled_tokens, sched.scheduler_config.max_num_batched_tokens) > 1
        and not sched.cache_config.enable_prefix_caching
        and not sched.kv_cache_manager.enable_caching
        and sched.cache_config.mamba_cache_mode == "none"
        and sched.vllm_config.speculative_config is None
        and not sched.num_spec_tokens and not sched.num_lookahead_tokens
        and sched.connector is None and sched.ec_connector is None
        and not sched.use_v2_model_runner and not sched.is_encoder_decoder
    )


class _Session:
    def __init__(self, directory, digest):
        self.digest = digest
        self.ranks = [directory / f"rank-{i}.ready" for i in range(4)]
        self.tickets = directory / "tickets"
        self.receipts = directory / "scheduler.jsonl"
        self.warmup = None
        # The launcher gives each service a fresh shared directory. Claim it
        # in EngineCore only, even when every spawned process calls install().
        if any(p.exists() or p.is_symlink() for p in self.ranks):
            raise RuntimeError("stale worker readiness in X_PREFIX_DIR")
        self.tickets.mkdir(exist_ok=True)
        if self.tickets.is_symlink() or any(self.tickets.iterdir()):
            raise RuntimeError("stale prefix tickets in X_PREFIX_DIR")
        self.receipts.touch(exist_ok=False)

    def ready(self):
        expected = self.digest.encode("ascii")
        try:
            return all(
                not p.is_symlink() and p.read_bytes() in (expected, expected + b"\n")
                for p in self.ranks
            )
        except OSError:
            return False

    def record(self, sched, output, modes):
        if not output.scheduled_new_reqs:
            return
        with self.receipts.open("a", encoding="utf-8") as file:
            for row in output.scheduled_new_reqs:
                rid = row.req_id
                mode = modes.get(rid, "native")
                count = output.num_scheduled_tokens[rid]
                if mode == "hot":
                    if row.num_computed_tokens != PREFIX or not 1 < count <= PREFIX:
                        raise RuntimeError("inconsistent prefix admission")
                    req = sched.requests[rid]
                    # HYPIC supplies external state. Keep native APC counters at zero.
                    if req.prefill_stats is not None:
                        req.prefill_stats.set(
                            num_prompt_tokens=PROMPT, num_local_cached_tokens=0,
                            num_external_cached_tokens=PREFIX,
                        )
                    ticket = self.tickets / hashlib.sha256(rid.encode()).hexdigest()
                    with ticket.open("x", encoding="ascii") as f:
                        f.write(self.digest)
                elif mode == "cold" and count < PREFIX and sched.running[0].request_id == rid:
                    self.warmup = sched.running[0]
                file.write(json.dumps(dict(
                    step=sched.current_step, request_id=rid, mode=mode,
                    prefix_sha=self.digest if mode != "native" else None,
                    num_computed_tokens=row.num_computed_tokens,
                    num_scheduled_tokens=count, block_counts=list(map(len, row.block_ids)),
                )) + "\n")


@contextmanager
def _override(sched, name, hook):
    previous = vars(sched).get(name)
    setattr(sched, name, hook)
    try:
        yield
    finally:
        if previous is None:
            delattr(sched, name)
        else:
            setattr(sched, name, previous)


def _schedule(sched, native, session, waiting_status, throttle_prefills):
    modes = {}
    advanced = []
    ready = None

    first = session.warmup
    if first is not None and (first not in sched.running or first.num_preemptions):
        first = session.warmup = None

    # Select only the actual queue head, after RUNNING has consumed its budget
    # and before 0.30 computes the WAITING row's query length. A nonzero
    # position takes the existing "already computed" branch. With APC off and
    # no attached blocks, allocate_slots reserves [0, PREFIX + query) natively.
    select = sched._select_waiting_queue_for_scheduling

    def select_head():
        nonlocal ready
        queue = select()
        if queue:
            req = queue.peek_request()
            if req.status == waiting_status and _matches(req, session.digest):
                if ready is None:
                    ready = session.ready()
                if ready:
                    advanced.append(req)
                    req.num_computed_tokens = PREFIX
                    modes[req.request_id] = "hot"
                else:
                    modes[req.request_id] = "cold"
        return queue

    # 0.30 calls this after its budget/threshold checks and before allocate_slots.
    # A one-token slice routes to decode, which has no GDN prefill restore path.
    # Returning zero keeps that new row in WAITING for the next step.
    reserve = sched._reserve_prefill_lookahead

    def limit(req, start, count):
        n = reserve(req, start, count)
        mode = modes.get(req.request_id)
        if mode == "hot" and n == 1:
            return 0
        if mode == "cold" or req is first:
            return min(n, PREFIX - start)
        return n

    try:
        with (
            _override(sched, "_select_waiting_queue_for_scheduling", select_head),
            _override(sched, "_reserve_prefill_lookahead", limit),
        ):
            output = native(sched, throttle_prefills=throttle_prefills)
    finally:
        # Allocation may fail. Unadmitted rows need a fresh four-rank check.
        for req in advanced:
            if req.status == waiting_status:
                req.num_computed_tokens = 0
    if first is not None and first.num_computed_tokens >= PREFIX:
        session.warmup = None
    session.record(sched, output, modes)
    return output


def install():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    native = Scheduler.schedule
    if getattr(native, "_hypic_prefix", False):
        return
    directory = Path(os.environ["X_PREFIX_DIR"])
    digest = os.environ["X_PREFIX_SHA"]
    if not directory.is_absolute() or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("expected absolute X_PREFIX_DIR and SHA-256 X_PREFIX_SHA")

    @wraps(native)
    def schedule(self, throttle_prefills=False):
        session = getattr(self, "_hypic_prefix_session", None)
        if not (self.waiting or self.skipped_waiting or (session and session.warmup)):
            return native(self, throttle_prefills=throttle_prefills)
        if not _supported(self):
            return native(self, throttle_prefills=throttle_prefills)
        if session is None:
            session = self._hypic_prefix_session = _Session(directory, digest)
        return _schedule(self, native, session, RequestStatus.WAITING, throttle_prefills)

    schedule._hypic_prefix = True
    Scheduler.schedule = schedule
