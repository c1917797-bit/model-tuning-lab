"""Shared expected schedule for an uncached, synchronous, all-active diagnostic batch.

There is no device or inference code here. The controller must verify every row
against observed scheduler positions and visible cumulative output before use.
"""

import hashlib
from pathlib import Path


MAX_PASSES = 125
OUTPUT_LIMIT = 129


def code_pin():
    path = Path(__file__)
    raw = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def _positive(value):
    return type(value) is int and value > 0


def derive(lengths, chunk):
    """Use one full prompt traversal for warmup, then one for the physical capture."""
    if not (_positive(chunk) and lengths and all(_positive(n) and n > 1 for n in lengths)):
        raise ValueError("invalid synchronous profile lengths or chunk")
    passes = [(n + chunk - 1) // chunk for n in lengths]
    n, pure = max(passes), min(passes)
    if n == 1:
        return None
    if n > MAX_PASSES:
        raise ValueError("profile chunk count exceeds bounded decode reserve")
    return dict(warmup=n + 1, prefill=pure, mixed=n - pure, passes=n, chunk=chunk)


def build(lengths, settings):
    """Return None for the established single-step path, which retains its own validation."""
    enabled = settings.get("chunked_prefill", True)
    if type(enabled) is not bool:
        raise ValueError("ambiguous profile chunk setting")
    if not enabled or "prefill_chunk" not in settings:
        return None
    plan = derive(lengths, settings["prefill_chunk"])
    if plan is None:
        return None
    keys = ("tp", "dp", "max_num_seqs", "max_num_batched_tokens", "max_model_len")
    if (
        not all(_positive(settings.get(key)) for key in keys)
        or any(
            type(settings.get(k)) is not int or settings[k] != v
            for k, v in (("pp", 1), ("mtp", 0), ("prefix_cache", 0))
        )
        or not settings["dp"] <= len(lengths) <= 16
        or max(lengths) + OUTPUT_LIMIT > settings["max_model_len"]
    ):
        raise ValueError("invalid cold chunked profile layout or context")
    # After the first pass, the remaining portion or one decode position for
    # each request never exceeds its first allocation. No queued slots allowed.
    for replica in range(settings["dp"]):
        local = lengths[replica :: settings["dp"]]
        if (
            len(local) > settings["max_num_seqs"]
            or sum(min(plan["chunk"], n) for n in local) > settings["max_num_batched_tokens"]
        ):
            raise ValueError("replica cannot fit the chunked profiling step")
    return plan


def _step(plan, index):
    if (
        type(index) is not int
        or not 0 <= index < plan["warmup"] + plan["prefill"] + OUTPUT_LIMIT - 1
    ):
        raise ValueError("profile step outside the output budget")
    return index if index < plan["warmup"] else index - plan["warmup"]


def phase(plan, index):
    step = _step(plan, index)
    if index < plan["warmup"]:
        return "warmup"
    if step < plan["prefill"]:
        return "prefill"
    return "mixed" if step < plan["passes"] else "decode"


def frame(lengths, plan, index):
    """Return per-slot [computed before, scheduled, input work, cumulative output]."""
    step = _step(plan, index)
    chunk = plan["chunk"]
    slots = []
    for n in lengths:
        blocks = (n + chunk - 1) // chunk
        if step < blocks:
            offset = step * chunk
            width = min(n - offset, chunk)
            slots.append([offset, width, width, int(offset + width == n)])
        else:
            prior = step - blocks
            slots.append([n + prior, 1, 0, prior + 2])
    return slots
