"""Offer the same arrival mix to every layout. Estimate demand, never measured speed."""

from __future__ import annotations

import math
from switch_trial import digest, require
from switch_tuning import positive, queue_bound


def distribution(case):
    loads = case["workloads"]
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
    for w, row in zip(loads, mix):
        require(
            row["workload_sha256"] == digest(w)
            and type(row["concurrency"]) is int
            and w["batch"] <= row["concurrency"] <= 65536,
            "traffic identity or concurrency",
        )
        hit = row["cache_hit_rate"]
        require(
            type(hit) in (float, int)
            and 0 <= hit <= 1
            and isinstance(row["arrivals_ms"], list)
            and len(row["arrivals_ms"]) == row["concurrency"],
            "incomplete arrival trace or cache profile",
        )
        queue_bound(row["arrivals_ms"], 1, 0.0)
    return mix


def demand(case, cfg):
    """Fixed workload weights. Estimate batching wait under a FIFO timeout, ignoring service."""
    mix = distribution(case)
    total = sum(w["weight"] for w in case["workloads"])
    output = []
    for w, row in zip(case["workloads"], mix):
        wait = queue_bound(
            row["arrivals_ms"], cfg["batch"] * cfg["dp"], case.get("batch_timeout_ms", 0.0)
        )
        output.append(
            dict(
                weight=w["weight"] / total,
                hit=row["cache_hit_rate"],
                queue_p95_ms=wait["p95_wait_ms"],
                concurrency=row["concurrency"],
                load=row["concurrency"] / cfg["concurrency"],
                length=w["input_tokens"],
                decode=w["output_tokens"],
            )
        )
    return output


def cost(case, cfg, repeats):
    """Budget control plus treatment, incl. warmup. Use declared rates only, no guessed speedups."""
    pricing = case.get("price")
    if pricing is None:
        return None
    require(
        all(positive(pricing[k]) for k in ("prefill_tps", "decode_tps", "card_seconds"))
        and type(pricing["setup_s"]) in (int, float)
        and math.isfinite(pricing["setup_s"])
        and pricing["setup_s"] >= 0,
        "invalid cost model",
    )
    tokens = sum(
        w["batch"]
        * (w["input_tokens"] / pricing["prefill_tps"] + w["output_tokens"] / pricing["decode_tps"])
        for w in case["workloads"]
    )
    # Both arms have a fresh activation per cohort in switch_joint_evidence.collect.
    per_arm = (repeats + 1) * (tokens + len(case["workloads"]) * pricing["setup_s"])
    return per_arm * sum(c["tp"] * c["dp"] * c["pp"] for c in (case["baseline"], cfg))


def opportunity(profile, policy):
    """Only attributed, recoverable wall time can constrain a service milestone."""
    info = profile.get("attribution")
    if not info or not profile["hotspots"]:
        return dict(known=False)
    h = profile["hotspots"][0]
    matches = [
        r
        for r in info["source_map"]
        if r["label"] == h["label"] and r["shape"] == h["shape"] and r["dtype"] == h["dtype"]
    ]
    if len(matches) != 1:
        return dict(known=False)
    f = matches[0]["critical_fraction"]
    require(type(f) in (float, int) and 0 <= f <= 1, "bad exposed time")
    speed = policy.get("local_speedup_scenario", 2.0)
    goal = policy.get("wall_speedup_goal", 1.0)
    require(positive(goal) and positive(speed) and speed >= 1, "bad speedup scenario")
    # Removing one critical kernel cannot save more than removing its whole family.
    removable = (
        min(f, info["removable_chain_ns"] / info["span_ns"])
        if info["dominant"] == h["family"]
        else f
    )
    return dict(
        known=True,
        exposed=f,
        removable_upper=removable,
        local_speedup_assumption=speed,
        scenario_speedup=1 / (1 - min(removable, f * (1 - 1 / speed))),
        ceiling=1 / (1 - removable) if removable < 1 else None,
        cannot_reach=goal * (1 - removable) > 1,
        source=matches[0],
    )
