"""Find a small, reviewable capacity repair, never a throughput recommendation."""

from collections import Counter
from itertools import combinations, product

import switch_rewrite_capacity as capacity
import switch_space
from switch_trial import digest, require

# Keep the requested kernels, graph mode and speculative policy intact.
# The same card budget and prompt order must apply to every candidate.
AXES = (
    "prefill_chunk",
    "max_num_batched_tokens",
    "max_model_len",
    "kv_cache_gib",
    "max_num_seqs",
    "batch",
    "concurrency",
    "prefix_cache",
    "tp",
    "dp",
    "pp",
)


def _alternatives(case, cfg):
    space = case.get("space", {})
    require(type(space) is dict and space.keys() <= set(switch_space.AXES), "invalid repair axes")
    domains = {}
    for k in AXES:
        values = space.get(k, [cfg[k]])
        require(type(values) is list and 1 <= len(values) <= 32, "invalid repair domain size")
        for value in values:
            switch_space._axis(k, value)
        require(len(set(values)) == len(values), "duplicate repair point")
        if not case.get("chunked_prefill", True) and k == "prefill_chunk":
            continue
        if changed := sorted(set(values) - {cfg[k]}, key=lambda v: (abs(v - cfg[k]), v)):
            domains[k] = changed
    for distance in range(1, len(domains) + 1):
        for keys in combinations(domains, distance):
            for values in product(*(domains[k] for k in keys)):
                yield dict(zip(keys, values))


def suggest(plan, tokens, case, cfg, baseline=None):
    """Enumerate by increasing Hamming distance, with exact four-width verification."""
    report = baseline if baseline is not None else capacity.inspect(plan, tokens, case, cfg)
    require(
        report["plan_sha256"] == digest(plan)
        and report["case_sha256"] == digest(case)
        and report["cfg_sha256"] == digest(cfg)
        and report["tokens_sha256"] == digest(tokens),
        "different repair baseline",
    )
    budget = case.get("max_trials", 128)
    require(type(budget) is int and 1 <= budget <= 4096, "invalid repair trial budget")
    result = dict(
        baseline_sha256=digest(report),
        examined=0,
        budget=budget,
        changes=None,
        measured=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if report["feasible"]:
        return dict(result, status="keep_configuration")
    peak = report["batches"][-1]["workload"]
    screening = dict(case, workloads=[peak])
    cache = {}

    def remember(c, data):
        cache[c["dp"], c["prefill_chunk"]] = max(
            b["worst_batch"]["step_tokens"] for b in data["batches"]
        )

    remember(cfg, report)
    reasons = Counter()
    for changes in _alternatives(case, cfg):
        if result["examined"] >= budget:
            return dict(result, status="budget_exhausted", rejected=dict(reasons))
        result["examined"] += 1
        trial = dict(cfg, **changes)
        if (
            trial["prefix_cache"]
            or trial["tp"] * trial["dp"] * trial["pp"] != plan["arms"]["new_native"]["devices"]
        ):
            reasons["fixed_protocol"] += 1
            continue
        check = switch_space.estimate(screening, trial)
        if not check["feasible"]:
            reasons[check["reason"]] += 1
            continue
        need = cache.get((trial["dp"], trial["prefill_chunk"]))
        if need is not None and need > trial["max_num_batched_tokens"]:
            reasons["step_token_budget"] += 1
            continue
        actual = capacity.inspect(plan, tokens, case, trial, arm=report.get("round_robin_arm"))
        remember(trial, actual)
        if actual["feasible"]:
            result.update(
                status="review_configuration",
                changes=changes,
                changed_axes=len(changes),
                verified_capacity_sha256=digest(actual),
                worst_step_headroom=min(b["prefill_step_headroom"] for b in actual["batches"]),
                min_hbm_headroom_gib=min(b["estimate"]["headroom_gib"] for b in actual["batches"]),
            )
            return dict(result, rejected=dict(reasons))
        reasons[actual["reasons"][0]] += 1
    return dict(result, status="no_feasible_configuration_in_domains", rejected=dict(reasons))
