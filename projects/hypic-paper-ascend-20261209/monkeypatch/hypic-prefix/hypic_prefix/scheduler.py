"""One scheduler owns admission and LRU. Workers acknowledge slot generations."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import struct

ALIGN = 128
MIN_PREFIX = 1024
MAX_PREFIX = 16384
SLOTS = 2


def _eligible(req):
    ids = req.prompt_token_ids
    if (
        ids is None or len(ids) < MIN_PREFIX + 2 or req.num_tokens != len(ids)
        or req.num_prompt_tokens != len(ids) or req.num_preemptions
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
    return True


def fixed_boundary(width):
    return type(width) is int and MIN_PREFIX<=width<=MAX_PREFIX and width%ALIGN==0


def _supported(sched):
    parallel = sched.parallel_config
    return (
        parallel.tensor_parallel_size == 4 and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and sched.dcp_world_size == sched.pcp_world_size == 1
        and (sched.scheduler_config.enable_chunked_prefill or (
            os.environ.get("HYPIC_NATIVE_BOUNDARIES")=="1"
            and fixed_boundary(sched.scheduler_config.long_prefill_token_threshold)
            and min(sched.max_num_scheduled_tokens,sched.scheduler_config.max_num_batched_tokens)
                >= sched.scheduler_config.long_prefill_token_threshold
        ))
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
    def __init__(self, directory):
        self.base = directory
        self.entries = OrderedDict()  # slot -> metadata, least recent first
        self.history = OrderedDict()  # digest only, never raw IDs
        self.epoch = 0
        # Allow one fragmented step, then one retry. A second failure routes
        # the remaining wait through the native queue, even under decode load.
        self.fragments = OrderedDict()
        self.trace = os.environ.get("HYPIC_TRACE") == "1"
        self.aligned = os.environ.get("HYPIC_NATIVE_BOUNDARIES") == "1"
        if any(directory.glob("*.ready")):
            raise RuntimeError("stale HYPIC session")
        self.tickets = directory / "tickets"
        self.tickets.mkdir(mode=0o700)
        for rank in range(4):
            (self.tickets/str(rank)).mkdir(mode=0o700)
        self.receipts = directory / "scheduler.jsonl"
        if self.trace:
            self.receipts.touch(mode=0o600, exist_ok=False)

    def ready(self, item):
        epoch = str(item["epoch"]).encode()
        try:
            for rank in range(4):
                path = self.base/f"slot-{item['slot']}-rank-{rank}.ready"
                if path.is_symlink() or path.read_bytes().strip() != epoch:
                    return False
            return True
        except OSError:
            return False

    def choose(self, req, maximum, selected, ready):
        # The device may only restore an *actual* recurrent boundary.
        # If two prompts share a shorter aligned span, compute that boundary
        # on the second prompt, then reuse it on subsequent arrivals.
        ids = req.prompt_token_ids
        # A forced cut changes recurrent rounding even before the first hit.
        # In aligned mode never shorten an otherwise unsplit native prefill,
        # round a chunk down to a page, or choose a shallower learned depth.
        # A short suffix fits even when the remaining budget could not have
        # admitted a full native prefix. Do not infer the original width from it.
        if self.aligned and (maximum > MAX_PREFIX or maximum % ALIGN or len(ids) < 2*maximum):
            return None
        n = min(maximum, len(ids)-2, MAX_PREFIX) // ALIGN * ALIGN
        if n < MIN_PREFIX:
            return None
        try:
            raw = struct.pack(f"<{n}I", *ids[:n])
        except (struct.error, TypeError, OverflowError):
            return None  # leave validation of malformed token IDs to vLLM
        live = sorted(self.entries.values(), key=lambda x:x["tokens"], reverse=True)
        for entry in live:
            size, slot = entry["tokens"], entry["slot"]
            if self.aligned and size != n:
                continue
            if size > n or hashlib.sha256(raw[:4*size]).hexdigest() != entry["prefix"]:
                continue
            if slot not in ready or any(x["slot"]==slot and x["mode"]=="cold" for x in selected.values()):
                return None
            return dict(entry, mode="hot")

        reserved = {x["slot"] for x in selected.values()}
        free = [x for x in range(SLOTS) if x not in self.entries and x not in reserved]
        victims = [x for x in self.entries if x in ready and x not in reserved]
        if not (free or victims):
            return None
        slot = (free or victims)[0]
        if self.aligned:
            digest = hashlib.sha256(raw).hexdigest()
            if any(x["prefix"]==digest for x in selected.values()):
                return None
            self.epoch += 1
            return dict(mode="cold", slot=slot, epoch=self.epoch, prefix=digest, tokens=n, seen=[])
        chain = hashlib.sha256(raw[:4*(MIN_PREFIX-ALIGN)])
        seen = []
        hit = None
        for size in range(MIN_PREFIX,n+1,ALIGN):
            chain.update(raw[4*(size-ALIGN):4*size])
            digest = chain.hexdigest()
            seen.append(digest)
            if digest in self.history:
                hit = (size,digest)
        size, digest = hit or (n,seen[-1])
        if any(x["prefix"]==digest for x in selected.values()):
            return None
        self.epoch += 1
        return dict(mode="cold", slot=slot, epoch=self.epoch, prefix=digest, tokens=size, seen=seen)

    def record(self, sched, output, selected):
        if not output.scheduled_new_reqs:
            return
        records = []
        for row in output.scheduled_new_reqs:
            rid = row.req_id
            self.fragments.pop(rid,None)
            item = selected.get(rid)
            count = output.num_scheduled_tokens[rid]
            if item and item["mode"]=="cold" and count != item["tokens"]:
                item = None  # native allocation got a partial slice
            if item:
                slot = item["slot"]
                n = item["tokens"]
                if item["mode"]=="hot":
                    if row.num_computed_tokens!=n or count<2 or slot not in self.entries:
                        raise RuntimeError("HYPIC inconsistent hot allocation")
                    if self.aligned and count!=n:
                        raise RuntimeError("HYPIC aligned admission width changed")
                    req = sched.requests[rid]
                    if req.prefill_stats is not None:
                        req.prefill_stats.set(num_prompt_tokens=req.num_prompt_tokens,
                            num_local_cached_tokens=0, num_external_cached_tokens=n)
                    self.entries.move_to_end(slot)
                else:
                    if row.num_computed_tokens:
                        raise RuntimeError("HYPIC inconsistent cold allocation")
                    for digest in item.pop("seen"):
                        self.history[digest] = None
                        self.history.move_to_end(digest)
                    while len(self.history)>4096:
                        self.history.popitem(last=False)
                    self.entries[slot] = dict(item)
                    self.entries.move_to_end(slot)
                ticket = hashlib.sha256(rid.encode()).hexdigest()
                raw = json.dumps(item).encode()
                for rank in range(4):
                    with (self.tickets/str(rank)/ticket).open("xb") as f:
                        f.write(raw)
            elif row.num_computed_tokens:
                raise RuntimeError("unexpected external prefix")
            if self.trace:
                records.append(json.dumps(dict(step=sched.current_step, request_id=rid,
                    mode=item["mode"] if item else "native", prefix_sha=item["prefix"] if item else None,
                    slot=item["slot"] if item else None, epoch=item["epoch"] if item else None,
                    prefix_tokens=item["tokens"] if item else 0,
                    num_computed_tokens=row.num_computed_tokens, num_scheduled_tokens=count,
                    block_counts=list(map(len, row.block_ids)))))
        if records:
            with self.receipts.open("a",encoding="utf-8") as out:
                out.write("\n".join(records)+"\n")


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
    selected, advanced = {}, []
    ready = {i for i,entry in session.entries.items() if session.ready(entry)}
    limit_tokens = min(sched.max_num_scheduled_tokens,sched.scheduler_config.max_num_batched_tokens)
    threshold = sched.scheduler_config.long_prefill_token_threshold
    if threshold>0:
        limit_tokens = min(limit_tokens,threshold)
    select = sched._select_waiting_queue_for_scheduling
    reserve = sched._reserve_prefill_lookahead

    def select_head():
        q = select()
        if q:
            req = q.peek_request()
            if (req.status==waiting_status and req.request_id not in selected
                    and session.fragments.get(req.request_id,0)<2 and _eligible(req)):
                item = session.choose(req,limit_tokens,selected,ready)
                if item:
                    selected[req.request_id] = item
                    if item["mode"]=="hot":
                        advanced.append(req)
                        req.num_computed_tokens = item["tokens"]
        return q

    def limit(req,start,count):
        n = reserve(req,start,count)
        item = selected.get(req.request_id)
        if item and item["mode"]=="hot" and session.aligned:
            # Do not let a leftover token budget split the reused suffix again.
            # A zero reservation defers this waiting request to the next step.
            wanted = min(limit_tokens, req.num_tokens-start)
            if n < wanted:
                rid = req.request_id
                session.fragments[rid] = session.fragments.get(rid,0)+1
                session.fragments.move_to_end(rid)
                if len(session.fragments)>4096:  # bound canceled requests
                    session.fragments.popitem(last=False)
                return 0
        if item and item["mode"]=="hot" and n==1:
            return 0
        if item and item["mode"]=="cold" and start==0:
            # Keep the native decision when an active batch left less room.
            # record() drops the ticket for a partial boundary.
            return n if session.aligned else min(n,item["tokens"])
        return n

    try:
        with (
            _override(sched,"_select_waiting_queue_for_scheduling",select_head),
            _override(sched,"_reserve_prefill_lookahead",limit),
        ):
            output = native(sched, throttle_prefills=throttle_prefills)
    finally:
        for req in advanced:
            if req.status==waiting_status:
                req.num_computed_tokens = 0
    session.record(sched,output,selected)
    return output


def install():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    native = Scheduler.schedule
    if getattr(native,"_hypic_prefix",False):
        return
    directory = Path(os.environ["X_PREFIX_DIR"])
    if not directory.is_absolute():
        raise ValueError("expected absolute service directory")

    @wraps(native)
    def schedule(self, throttle_prefills=False):
        if not (self.waiting or self.skipped_waiting) or not _supported(self):
            return native(self, throttle_prefills=throttle_prefills)
        session = getattr(self,"_hypic_prefix_session",None)
        if session is None:
            session = self._hypic_prefix_session = _Session(directory)
        return _schedule(self,native,session,RequestStatus.WAITING,throttle_prefills)

    schedule._hypic_prefix = True
    Scheduler.schedule = schedule
