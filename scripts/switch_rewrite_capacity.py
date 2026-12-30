"""Static admission of one fixed-batch query_rewrite arm. No engine access."""

import switch_query_rewrite
import switch_rewrite_execution as execution
import switch_rewrite_metrics
import switch_space
from switch_rewrite_dataset import WIDTHS, check_token_bindings
from switch_trial import digest, require
from switch_tuning import bound_sha


def _count(value):
    return type(value) is int and 0 < value < 2**31


def screen_trace(case):
    """Validate the timed target cohort shared with four separately calibrated groups."""
    if "traffic" not in case:
        require(not case.get("batch_timeout_ms"), "batch timeout requires screening traffic")
        return None
    from switch_traffic import distribution, fits_window

    require(
        type(case["traffic"]) is list
        and not {
            "arrival_steps",
            "arrival_path",
            "arrival_tail",
            "speculation",
            "hypic_replay",
            "hypic_replay_sha256",
            "control_study",
        }.intersection(case),
        "expected standalone target screening traffic",
    )
    trace = distribution(case)
    # Even the largest allowed engine cycle cannot dispatch at its deadline.
    require(fits_window(case, 600), "arrival window exceeds maximum cycle timeout")
    loads = case["workloads"]
    require(
        tuple(w["batch"] for w in loads) == WIDTHS
        and all(
            w.keys() == {"input_tokens", "output_tokens", "weight", "batch"}
            and _count(w["input_tokens"])
            and _count(w["output_tokens"])
            and w["output_tokens"] >= 2
            and type(w["weight"]) in (int, float)
            and 0 < w["weight"] <= 2**31
            and row.keys() == {"workload_sha256", "concurrency", "cache_hit_rate", "arrivals_ms"}
            and row["concurrency"] == w["batch"]
            and row["cache_hit_rate"] == 0
            for w, row in zip(loads, trace)
        ),
        "need four cold screening groups matching the calibration widths",
    )
    return digest([loads, trace, case.get("batch_timeout_ms", 0)])


def fixed_profile(case):
    """Use only for an independent fixed run. Keep the original in the screening contract."""
    if screen_trace(case) is None:
        return case
    return {k: v for k, v in case.items() if k not in ("traffic", "batch_timeout_ms")}


def same_screen(case, priced):
    """Only bookkeeping added after pricing can differ from a reviewed timed screen."""
    pins = {"rewrite_reserves_sha256", "screen_allocation_sha256", "rewrite_profile_sha256"}
    same = digest(priced) == digest({k: v for k, v in case.items() if k not in pins})
    if "traffic" in priced or "traffic" in case:
        require(same, "different priced target screening traffic or case")
    return same


def check_target(case, manifest):
    """A fixed projection of a timed case requires the actual target inventory."""
    from switch_large_layout import TEXT

    pin = case.get("checkpoints", {}).get("target", {})
    model = case["model"]
    require(
        manifest is not None
        and pin.get("manifest_sha256") == digest(manifest)
        and pin.get("weights_sha256") == manifest["weights_sha256"]
        and pin.get("tokenizer_bundle_sha256") == manifest["tokenizer_bundle_sha256"]
        and model["config_sha256"] == manifest["config_sha256"]
        and model["architecture"] == manifest["architecture"] == "qwen3_5"
        and model.get("layer_types") == TEXT["layer_types"]
        and model["structure"]["hidden_size"] == TEXT["hidden_size"]
        and model["max_position_embeddings"] == TEXT["max_position_embeddings"]
        and model["dtype"] == manifest["dtype"] == "BF16",
        "timed screening requires the pinned 27B target",
    )


def _lengths(plan, tokens, case):
    # Width one is the original physical line order, including repeated text.
    # The metric checker proves every other width has the identical sequence.
    switch_rewrite_metrics.check_plan(plan, "coverage")
    keys = [g[0] for s in ("batches", "coverage") for g in plan[s][0]["groups"]]
    require(
        len(keys) == switch_query_rewrite.ROWS
        and len(plan["batches"][0]["groups"]) == switch_query_rewrite.COMMON,
        "expected complete primary and supplemental rewrite cohorts",
    )
    require(
        type(tokens) is dict
        and _count(tokens.get("max_position_embeddings"))
        and type(tokens.get("requests")) is dict
        and tokens["requests"].keys() == set(keys),
        "incomplete tokenizer lengths",
    )
    official = "schema" in tokens
    if official:
        require(
            tokens["schema"] == "switch-rewrite-tokenizer/v1"
            and bound_sha(tokens.get("tokenizer_bundle_sha256"))
            and bound_sha(tokens.get("config_sha256"))
            and bound_sha(tokens.get("request_order_sha256")),
            "incomplete tokenizer identity",
        )
    if "request_order_sha256" in tokens:
        require(tokens["request_order_sha256"] == digest(keys), "tokenizer request order")
    if "config_sha256" in tokens:
        require(
            tokens["config_sha256"] == case["model"].get("config_sha256"), "tokenizer config drift"
        )
    lengths = {}
    empty_ids = digest([])
    for i, key in enumerate(keys, 1):
        row = tokens["requests"][key]
        prompt = plan["prompts"][key]
        require(
            type(row) is dict
            and _count(row.get("input_tokens"))
            and (not official or {"prompt_sha256", "input_ids_sha256"} <= row.keys())
            and row.get("prompt_sha256", prompt) == prompt
            and (
                "input_ids_sha256" not in row
                or (bound_sha(row["input_ids_sha256"]) and row["input_ids_sha256"] != empty_ids)
            ),
            "invalid tokenizer record",
        )
        lengths[key] = (i, row["input_tokens"])
    check_token_bindings(plan["prompts"], tokens["requests"])
    return lengths


def routed(case, arm):
    """Restrict the exact estimate to named fixed arms that must prove their routes."""
    if (
        arm not in ("new_optimized", "old_best")
        or not execution.requires_routes(case, arm)
        or case["model"].get("architecture") != "qwen3_5"
        or case["model"].get("framework")
        not in (
            "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1",
            "vllm=0.30.0+empty|vllm_ascend=0.30.0|cann=9.2.1",
        )
        or case.get("traffic") is not None
        or case.get("batch_timeout_ms")
        or {
            "arrival_steps",
            "arrival_path",
            "arrival_tail",
            "hypic_replay",
            "hypic_replay_sha256",
        }.intersection(case)
    ):
        return False
    if arm == "old_best":
        return "target_replicas" not in case and "control_study" not in case
    if "target_replicas" in case:
        return "coordinated_dp" not in case and "control_study" not in case
    return case.get("control_study") == execution.CONTROL_STUDY


def _group(inputs, slots, chunk, draft, output, *, routed_dp=None):
    """Use the verified assignment for step demand only. Keep the memory upper bound."""

    def heavy(values):
        return sum(sorted(values, reverse=True)[:slots])

    if routed_dp is not None:
        require(
            _count(routed_dp) and slots == (len(inputs) + routed_dp - 1) // routed_dp,
            "invalid fixed replica count",
        )

    def peak(values):
        if routed_dp is None:
            return heavy(values)
        loads = [0] * min(len(inputs), routed_dp)
        for i, value in enumerate(values):
            loads[i % routed_dp] += value
        return max(loads)

    first = peak(min(x, chunk) for x in inputs)
    # At tick t a slot is prefilling, decoding or finished. Between transitions
    # to decode, per-slot demand can only decrease. Check at most width ticks.
    done = [(x + chunk - 1) // chunk for x in inputs]
    mixed = tick = 0
    if output > 1:
        for t in sorted(set(done))[:-1]:
            demand = peak(
                min(x - t * chunk, chunk) if t < end else (1 + draft if t < end + output - 1 else 0)
                for x, end in zip(inputs, done)
            )
            if demand > mixed:
                mixed, tick = demand, t
    return dict(
        input_tokens=sum(inputs),
        first_prefill_tokens=first,
        mixed_tokens=mixed,
        step_tokens=max(first, mixed),
        peak_step=1 if first >= mixed else tick + 1,
        max_prefill_steps=max(done),
        aligned_context_tokens_per_replica=heavy(
            ((x + output + draft + 15) // 16) * 16 for x in inputs
        ),
    )


def _section(name, spec, lengths, cfg, slots, output, limit, chunked, routed_dp=None):
    groups = []
    longest = None
    draft = cfg["mtp"]
    for i, keys in enumerate(spec["groups"], 1):
        inputs = []
        for key in keys:
            line, size = lengths[key]
            inputs.append(size)
            if longest is None or size > longest["input_tokens"]:
                required = size + output + draft
                longest = dict(
                    section=name,
                    group=i,
                    line=line,
                    input_tokens=size,
                    required_context=required,
                    context_headroom=limit - required,
                )
        chunk = cfg["prefill_chunk"] if chunked else max(inputs)
        peak = _group(inputs, slots, chunk, draft, output, routed_dp=routed_dp)
        groups.append(dict(section=name, group=i, **peak))
    reasons = []
    if longest["context_headroom"] < 0:
        reasons.append("context")
    for key, reason in (
        ("first_prefill_tokens", "first_prefill_budget"),
        ("mixed_tokens", "mixed_token_budget"),
    ):
        if any(g[key] > cfg["max_num_batched_tokens"] for g in groups):
            reasons.append(reason)
    return dict(
        groups=len(groups),
        padding=spec.get("padding", 0),
        scheduled_requests=spec["batch"] * len(groups),
        worst_request=longest,
        worst_batch=max(groups, key=lambda g: g["step_tokens"]),
        worst_prefill=max(groups, key=lambda g: g["first_prefill_tokens"]),
        worst_context_batch=max(groups, key=lambda g: g["aligned_context_tokens_per_replica"]),
        demand_reasons=reasons,
    )


def _width(plan, tokens, case, cfg, index, lengths, routed_dp=None):
    width = plan["batches"][index]["batch"]
    output = plan["max_tokens"]
    # One estimate per width. The max is exact for context feasibility and
    # switch_space sizes the cache at full configured occupancy independently
    # of the input distribution. Do not shrink the caller's runtime limits.
    work = dict(
        input_tokens=max(n for _, n in lengths.values()),
        output_tokens=output,
        batch=width,
        weight=1,
    )
    estimate = switch_space.estimate(dict(case, workloads=[work]), cfg)
    slots = (width + cfg["dp"] - 1) // cfg["dp"]
    model_limit = case["model"]["max_position_embeddings"]
    token_limit = tokens["max_position_embeddings"]
    limit = min(cfg["max_model_len"], model_limit, token_limit)
    sections = {
        key: _section(
            key,
            plan[key][index],
            lengths,
            cfg,
            slots,
            output,
            limit,
            case.get("chunked_prefill", True),
            routed_dp,
        )
        for key in ("batches", "coverage")
    }
    reasons = []
    if not estimate["feasible"]:
        reasons.append(estimate["reason"])
    conditions = (
        (cfg["prefix_cache"] != 0, "prefix_cache"),
        (cfg["tp"] * cfg["dp"] * cfg["pp"] != plan["arms"]["new_native"]["devices"], "arm_devices"),
        (model_limit != token_limit, "position_limit_mismatch"),
        (cfg["max_model_len"] > min(model_limit, token_limit), "context"),
        (slots > cfg["batch"], "workload_batch"),
        (width > cfg["concurrency"], "concurrency"),
        (
            max(slots, cfg["batch"]) > cfg["max_num_seqs"]
            or cfg["concurrency"] > cfg["max_num_seqs"] * cfg["dp"],
            "scheduler_capacity",
        ),
        (
            switch_space.token_floor(case, cfg, work["input_tokens"])
            > cfg["max_num_batched_tokens"],
            "token_budget",
        ),
        (estimate.get("headroom_gib", 0) < 0, "hbm"),
    )
    reasons.extend(reason for failed, reason in conditions if failed)
    for part in sections.values():
        reasons.extend(part["demand_reasons"])

    def worst(key, metric):
        return max((part[key] for part in sections.values()), key=lambda row: row[metric])

    peak = worst("worst_batch", "step_tokens")
    return dict(
        batch=width,
        feasible=not reasons,
        reasons=list(dict.fromkeys(reasons)),
        sections=sections,
        workload=work,
        estimate=estimate,
        memory_estimated="headroom_gib" in estimate,
        required_per_replica=slots,
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        prefill_step_headroom=cfg["max_num_batched_tokens"] - peak["step_tokens"],
        worst_request=worst("worst_request", "input_tokens"),
        worst_batch=peak,
        worst_prefill=worst("worst_prefill", "first_prefill_tokens"),
        worst_context_batch=worst("worst_context_batch", "aligned_context_tokens_per_replica"),
    )


def inspect(plan, tokens, case, cfg, *, arm=None):
    """Check all four widths including tail padding for one frozen runtime arm."""
    require(
        type(case) is dict
        and type(case.get("model")) is dict
        and type(case.get("chunked_prefill", True)) is bool
        and case.get("traffic") is None
        and not case.get("batch_timeout_ms")
        and "speculation" not in case
        and type(case.get("workloads")) is list
        and case["workloads"]
        and all(type(w) is dict and "vision" not in w for w in case["workloads"]),
        "fixed text capacity requires a standalone switch-space case",
    )
    lengths = _lengths(plan, tokens, case)
    bound = (
        cfg["dp"] > 1
        and routed(case, arm)
        and plan.get("scope") == "offline_engine"
        and arm in plan["arms"]
        and execution.required(plan)
        and tokens.get("schema") == "switch-rewrite-tokenizer/v1"
        and tokens["tokenizer_bundle_sha256"] == plan["arms"][arm].get("tokenizer_sha256")
        and cfg["tp"] * cfg["pp"] * cfg["dp"] == plan["arms"][arm].get("devices")
    )
    batches = [
        _width(plan, tokens, case, cfg, i, lengths, cfg["dp"] if bound else None)
        for i in range(len(plan["batches"]))
    ]
    reasons = list(dict.fromkeys(r for b in batches for r in b["reasons"]))
    return dict(
        schema="switch-rewrite-capacity/v1",
        scope="offline_capacity",
        plan_sha256=digest(plan),
        tokens_sha256=digest(tokens),
        case_sha256=digest(case),
        cfg_sha256=digest(cfg),
        **({"round_robin_arm": arm} if bound else {}),
        requests=len(lengths),
        max_tokens=plan["max_tokens"],
        chunked_prefill=case.get("chunked_prefill", True),
        feasible=not reasons,
        reasons=reasons,
        batches=batches,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
