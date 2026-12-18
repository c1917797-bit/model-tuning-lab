"""Opt-in scheduling experiment for the Q32 diagnostic, never a production default."""
from functools import wraps
from importlib.metadata import version
import json
import os
from pathlib import Path


CAP = 4480   # Five historical 896-token blocks; keep the engine's global ceiling.
MAX = 8064


def check(ok, msg):
    if not ok:
        raise RuntimeError("Q32 P-PAS probe: " + msg)


def under_pressure(prefills, decodes):
    return prefills >= 2 and decodes > 0


def run_step(scheduler, native, trace, *args, expected=MAX, cap=CAP, **kwargs):
    running = scheduler.running
    active = sum(r.num_computed_tokens >= r.num_prompt_tokens for r in running)
    prefills = len(running) - active + len(scheduler.waiting) + len(scheduler.skipped_waiting)
    if not under_pressure(prefills, active):
        return native(scheduler, *args, **kwargs)
    # This canary only supports local, text-only, block-aligned TP4 scheduling.
    check(scheduler.need_mamba_block_aligned_split and scheduler.num_spec_tokens == 1
          and scheduler.cache_config.enable_prefix_caching
          and scheduler.scheduler_config.enable_chunked_prefill
          and scheduler.max_num_scheduled_tokens == expected
          and scheduler.parallel_config.tensor_parallel_size == 4
          and scheduler.connector is None and scheduler.ec_connector is None
          and 0 < scheduler.cache_config.block_size <= cap
          and cap % scheduler.cache_config.block_size == 0, "unexpected scheduler ABI or configuration")
    hook = "_mamba_block_aligned_split"
    check(hook not in vars(scheduler), "conflicting scheduling hook")
    original = getattr(scheduler, hook)
    reserved = {}
    changed = {}

    def limit(request, num_new_tokens, num_new_local_computed_tokens=0,
              num_external_computed_tokens=0):
        start = (request.num_computed_tokens + num_new_local_computed_tokens
                 + num_external_computed_tokens)

        def aligned(count):
            return original(request, count, num_new_local_computed_tokens,
                            num_external_computed_tokens)

        ordinary = aligned(num_new_tokens)
        if start >= request.num_prompt_tokens:
            return ordinary
        key = request.request_id
        check(key not in reserved, "double reservation")
        left = cap - sum(reserved.values())
        # Preserve native alignment and MTP lookahead. Do not invent a
        # scheduler block, scale decode rows, or touch cached-token offsets.
        if ordinary > left:
            offer = aligned(left) if left else 0
            changed[key] = ordinary
        else:
            offer = ordinary
        check(0 <= offer <= min(left, ordinary), "unexpected alignment")
        # Conservatively keep unused reservations if allocation later fails.
        reserved[key] = offer
        return offer

    setattr(scheduler, hook, limit)
    try:
        result = native(scheduler, *args, **kwargs)
    finally:
        delattr(scheduler, hook)
    counts = result.num_scheduled_tokens
    used = sum(counts.get(k, 0) for k in reserved)
    check(all(0 <= counts.get(k, 0) <= n for k, n in reserved.items()), "allocation drift")
    admitted = sum(0 < counts.get(k, 0) < old for k, old in changed.items())
    trace.write(json.dumps(dict(ceiling=expected, cap=cap, prefills=prefills, decodes=active, reserved=sum(reserved.values()),
                                used=used, limited=len(changed), admitted=admitted)) + "\n")
    return result


def register():
    dest = os.environ.get("Q38_PPAS_TRACE")
    if not dest:
        return
    check(Path(dest).is_absolute(), "use a fresh absolute trace filename")
    check(all(version(n).split("+")[0] == "0.30.0" for n in ("vllm", "vllm-ascend")),
          "expected 0.30.0")
    ceiling = int(os.environ.get("Q38_PPAS_CEILING", str(MAX)))
    cap = {MAX: CAP, 4096: 2688}[ceiling]
    from vllm.v1.core.sched.scheduler import Scheduler
    native = Scheduler.schedule
    if getattr(native, "_q38_ppas_probe", False):
        return

    @wraps(native)
    def schedule(self, *args, **kwargs):
        if not hasattr(self, "_q38_ppas_trace"):
            self._q38_ppas_trace = Path(dest).open("x", encoding="utf-8", buffering=1)
        return run_step(self, native, self._q38_ppas_trace, *args, expected=ceiling, cap=cap, **kwargs)

    schedule._q38_ppas_probe = True
    Scheduler.schedule = schedule
