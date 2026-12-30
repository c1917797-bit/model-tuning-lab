"""Offer the same arrival mix to every layout. Estimate demand, never measured speed."""

from __future__ import annotations

from fractions import Fraction
from heapq import merge
from itertools import repeat
import math
import sys

import switch_visual_tokens
from switch_phase_pair import signature
from switch_trial import digest, require
from switch_tuning import positive, queue_bound


def _count(x):
    return type(x) is int and 1 <= x < 2**31


def _nonnegative(x):
    return type(x) in (float, int) and 0 <= x <= sys.float_info.max


def _workloads(case):
    loads = case.get("workloads")
    require(
        isinstance(loads, list)
        and 1 <= len(loads) <= 256
        and all(isinstance(w, dict) and _count(w.get("batch")) for w in loads),
        "invalid traffic workloads",
    )
    return loads


def distribution(case):
    loads = _workloads(case)
    mix = case.get("traffic")
    if mix is None:
        return [
            dict(
                concurrency=w["batch"],
                cache_hit_rate=0.0,
                arrivals_ms=[0] * w["batch"],
                workload_sha256=digest(w),
            )
            for w in loads
        ]
    require(isinstance(mix, list) and len(mix) == len(loads), "missing traffic class")
    require(_nonnegative(case.get("batch_timeout_ms", 0)), "invalid batching timeout")
    for w, row in zip(loads, mix):
        require(
            isinstance(row, dict)
            and row.get("workload_sha256") == digest(w)
            and type(row.get("concurrency")) is int
            and w["batch"] <= row["concurrency"] <= 65536,
            "traffic identity or concurrency",
        )
        hit, arrivals = row.get("cache_hit_rate"), row.get("arrivals_ms")
        require(
            type(hit) in (float, int)
            and 0 <= hit <= 1
            and isinstance(arrivals, list)
            and len(arrivals) == row["concurrency"]
            and all(
                _nonnegative(t) and (not i or t >= arrivals[i - 1]) for i, t in enumerate(arrivals)
            ),
            "incomplete arrival trace or cache profile",
        )
    return mix


def _schedule(case):
    """Request counts, activation count and last arrival in the original milliseconds."""
    if case.get("traffic") is None:
        loads = _workloads(case)
        return [w["batch"] for w in loads], len(loads), 0
    mix = distribution(case)
    return [r["concurrency"] for r in mix], 1, max(r["arrivals_ms"][-1] for r in mix)


def request_count(case):
    """Requests in one arm of one round, excluding any repetition multiplier."""
    return sum(_schedule(case)[0])


def fits_window(case, timeout_s):
    """The last release must be dispatchable before the collector's exclusive ns deadline."""
    _, _, last_ms = _schedule(case)
    return positive(timeout_s) and timeout_s <= 3600 and last_ms <= (int(timeout_s * 1e9) - 1) / 1e6


def _mixed_waits(mix, width, timeout, observe=None):
    """One FIFO, with equal timestamps ordered by workload and then request index."""
    waits = [[] for _ in mix]
    pending = []

    def dispatch(elapsed):
        first = pending[0][0]
        if observe is not None:
            observe(pending)
        for arrival, index in pending:
            # Subtraction at fractional deadlines can round just outside the interval.
            waits[index].append(max(0, min(timeout, elapsed - (arrival - first))))
        pending.clear()

    streams = [zip(row["arrivals_ms"], repeat(i)) for i, row in enumerate(mix)]
    for t, i in merge(*streams):
        # A request exactly on the deadline can still fill this batch.
        if pending and t > pending[0][0] + timeout:
            dispatch(timeout)
        pending.append((t, i))
        if len(pending) == width:
            dispatch(t - pending[0][0])
    if pending:
        dispatch(timeout)
    return [sorted(times)[math.ceil(0.95 * len(times)) - 1] for times in waits]


def demand(case, cfg, *, packing=False):
    """Fixed workload weights. Estimate batching wait under a FIFO timeout, ignoring service."""
    mix = distribution(case)
    require(
        isinstance(cfg, dict)
        and all(_count(cfg.get(k)) for k in ("batch", "dp", "concurrency"))
        and _count(cfg.get("max_num_seqs", cfg["batch"])),
        "invalid batching capacity",
    )
    require(
        all(
            _nonnegative(w.get("weight"))
            and 0 < w["weight"] <= 2**31
            and _count(w.get("input_tokens"))
            and _count(w.get("output_tokens"))
            for w in case["workloads"]
        ),
        "invalid workload demand",
    )
    total = sum(w["weight"] for w in case["workloads"])
    timeout = case.get("batch_timeout_ms", 0.0)
    width = cfg["batch"] * cfg["dp"]
    opportunity = None
    if case.get("traffic") is None:
        delays = [queue_bound(r["arrivals_ms"], width, timeout)["p95_wait_ms"] for r in mix]
    else:
        dp = cfg["dp"]
        width = min(width, cfg["concurrency"], cfg.get("max_num_seqs", cfg["batch"]) * dp)
        if packing:
            inputs = [w["input_tokens"] for w in case["workloads"]]
            if case.get("chunked_prefill", True):
                require(_count(cfg.get("prefill_chunk")), "invalid screening prefill chunk")
                inputs = [min(n, cfg["prefill_chunk"]) for n in inputs]
            opportunity = [[0, 0] for _ in mix]

            def observe(group):
                # Offered work only. Rotating the first round-robin lane leaves
                # its maximum unchanged. Do not assign routes to real requests.
                active = min(len(group), dp)
                lanes = [0] * active
                for pos, (_, i) in enumerate(group):
                    lanes[pos % dp] += inputs[i]
                peak = max(lanes)
                for _, i in group:
                    opportunity[i][0] += active
                    opportunity[i][1] += peak

        delays = _mixed_waits(mix, width, timeout, observe if packing else None)
    output = []
    for w, row, delay in zip(case["workloads"], mix, delays):
        output.append(
            dict(
                weight=w["weight"] / total,
                hit=row["cache_hit_rate"],
                queue_p95_ms=delay,
                concurrency=row["concurrency"],
                load=row["concurrency"] / cfg["concurrency"],
                length=w["input_tokens"],
                decode=w["output_tokens"],
            )
        )
    if opportunity is not None:
        for item, (active, peak) in zip(output, opportunity):
            item.update(
                offered_dp_fill=active / (item["concurrency"] * dp),
                offered_peak_tokens=peak / item["concurrency"],
            )
    return output


def quote(case, cfg, repeats):
    """Price both arms and warmup. Round up once, before converting to display seconds."""
    pricing = case.get("price")
    if pricing is None:
        return dict(card_seconds=None)
    require(
        isinstance(pricing, dict)
        and all(
            _nonnegative(pricing.get(k)) and pricing[k] > 0
            for k in ("prefill_tps", "decode_tps", "card_seconds")
        )
        and _nonnegative(pricing.get("setup_s"))
        and _nonnegative(pricing.get("reprofile_s", 0))
        and type(repeats) is int
        and 0 <= repeats < 2**31,
        "invalid cost model",
    )
    arms = (case.get("baseline"), cfg)
    require(
        all(
            isinstance(c, dict) and all(_count(c.get(k)) for k in ("tp", "dp", "pp")) for c in arms
        ),
        "invalid device count",
    )
    counts, activations, offset_ms = _schedule(case)
    require(
        all(_count(w.get(k)) for w in case["workloads"] for k in ("input_tokens", "output_tokens")),
        "invalid workload token count",
    )
    # Charge all work plus the full arrival span even when processing overlaps releases.
    # A cache hit estimate is a ranking feature and never reduces the budget.
    # Keep JSON decimal inputs exact. A binary64 sum can move a charge to
    # either side of an integer nanosecond before the admission check.
    inputs = sum(n * w["input_tokens"] for n, w in zip(counts, case["workloads"]))
    outputs = sum(n * w["output_tokens"] for n, w in zip(counts, case["workloads"]))
    tokens = inputs / Fraction(str(pricing["prefill_tps"])) + outputs / Fraction(
        str(pricing["decode_tps"])
    )
    visual = switch_visual_tokens.inspect(case)
    if visual:
        rate = pricing.get("vision_patches_per_s")
        require(_nonnegative(rate) and rate > 0, "missing vision_patches_per_s")
        tokens += sum(n * v["patches"] for n, v in zip(counts, visual) if v) / Fraction(str(rate))
    per_arm = (repeats + 1) * (
        tokens + activations * Fraction(str(pricing["setup_s"])) + Fraction(str(offset_ms)) / 1000
    )
    charge = per_arm * sum(c["tp"] * c["dp"] * c["pp"] for c in arms)
    if "speculation" in case and any(c["mtp"] for c in arms):
        # Price every extra position, including verification, even on a
        # rejected draft. Reserve the full padded width on the final round.
        rate = pricing.get("draft_tps")
        require(_nonnegative(rate) and rate > 0, "missing draft_tps")
        require(all(type(c["mtp"]) is int and c["mtp"] >= 0 for c in arms), "invalid draft width")
        rounds = outputs - sum(counts)
        charge += (
            (repeats + 1)
            * rounds
            * sum(c["tp"] * c["dp"] * c["pp"] * c["mtp"] for c in arms)
            / Fraction(str(rate))
        )
    # One post-treatment capture, including its own activation and release.
    charge += Fraction(str(pricing.get("reprofile_s", 0))) * cfg["tp"] * cfg["dp"] * cfg["pp"]
    require(0 < charge <= sys.float_info.max, "non-finite card-second estimate")
    return dict(card_seconds=float(charge), screen_quote_ns=math.ceil(charge * 10**9))


def quote_ns(case, cfg, repeats):
    """Authoritative integer screen price. Unpriced cases have no reserve."""
    return quote(case, cfg, repeats).get("screen_quote_ns")


def cost(case, cfg, repeats):
    """Compatibility estimate in seconds. Use quote_ns for accounting."""
    return quote(case, cfg, repeats)["card_seconds"]


def opportunity(profile, policy):
    """Only attributed, recoverable wall time can constrain a service milestone."""
    info = profile.get("attribution")
    review = profile.get("site_review") if profile.get("source") == "rewrite_msprof" else None
    if review:
        require(
            profile["dominant"] == "compute" and review["scope"] == "offline_review_only",
            "unsupported runtime opportunity",
        )
        info = dict(source_map=[review["source"]], dominant="compute", span_ns=review["span_ns"])
    if not info or not profile["hotspots"]:
        return dict(known=False)
    h = profile["hotspots"][0]
    shape, dtype = signature(profile, h)
    matches = [
        r
        for r in info["source_map"]
        if r["label"] == h["label"] and r["shape"] == shape and r["dtype"] == dtype
    ]
    if len(matches) != 1:
        return dict(known=False)
    f = matches[0]["critical_fraction"]
    require(type(f) in (float, int) and 0 <= f <= 1, "bad exposed time")
    speed = policy.get("local_speedup_scenario", 2.0)
    goal = policy.get("wall_speedup_goal", 1.0)
    require(positive(goal) and positive(speed) and speed >= 1, "bad speedup scenario")
    # Removing one critical kernel cannot save more than removing its whole family.
    context = {}
    if review:
        row = matches[0]
        removable = min(
            row["critical_fraction_max"],
            (row["removable_ns"] + 2 * review["error_ns"]) / review["span_ns"],
        )
        context.update(scope=review["scope"], synthetic=review["synthetic"], service_evidence=False)
    else:
        removable = (
            min(f, info["removable_chain_ns"] / info["span_ns"])
            if info["dominant"] == h["family"]
            else f
        )
        if "removable_ns" in matches[0]:
            # A nearby alternate chain may contain other operators in the same family.
            removable = min(removable, matches[0]["removable_ns"] / info["span_ns"])
    return dict(
        **context,
        known=True,
        exposed=f,
        removable_upper=removable,
        local_speedup_assumption=speed,
        scenario_speedup=1 / (1 - min(removable, f * (1 - 1 / speed))),
        ceiling=1 / (1 - removable) if removable < 1 else None,
        cannot_reach=goal * (1 - removable) > 1,
        source=matches[0],
    )
