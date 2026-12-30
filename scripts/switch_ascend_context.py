"""CPU-only, full-question capacity and time preflight. Never authorize or run an engine."""

import switch_ascend_context_inputs as inputs
import switch_ascend_public_quality as public
import switch_rewrite_cost as cost
import switch_rewrite_preflight as prep
import switch_space
from switch_trial import digest, require, script_id


SCHEMA = "switch-ascend-public-context/v1"
NS = 1_000_000_000


def _rates(batches):
    # This is a conservative planning scenario, not a measured rate at concurrency 32.
    return {
        key: (min if key.endswith("_tps") else max)(b[key] for b in batches)
        for key in (
            "prefill_tps",
            "decode_tps",
            "draft_tps",
            "group_ns",
            "startup_ns",
            "release_ns",
        )
    }


def _budget(lengths, cap, generation, cfg, rates, timeout_s):
    width = generation["concurrency"]
    # The collector submits width together. Excess requests wait in the scheduler,
    # not in a truncated or resampled test. Price no wider than a reviewed batch.
    wave = min(cfg["dp"] * cfg["max_num_seqs"], max(cost.metrics.WIDTHS))
    segments = []
    for start in range(0, len(lengths), width):
        size = lengths[start : start + width]
        ns = 0
        for offset in range(0, len(size), wave):
            part = size[offset : offset + wave]
            ns += (
                cost._duration(sum(part), rates["prefill_tps"])
                + cost._duration(len(part) * cap, rates["decode_tps"])
                + cost._duration(len(part) * (cap - 1) * cfg["mtp"], rates["draft_tps"])
                + rates["group_ns"]
            )
        segments.append(
            dict(
                first=start + 1,
                last=start + len(size),
                input_tokens=sum(size),
                output_ceiling=len(size) * cap,
                draft_ceiling=len(size) * (cap - 1) * cfg["mtp"],
                estimated_ns=ns,
            )
        )
    total = sum(row["estimated_ns"] for row in segments)
    # switch_cycle_quality._live uses >= and one deadline for the entire round.
    return dict(
        segments=segments,
        round_ns=total,
        required_timeout_s=total // NS + 1,
        timeout_headroom_ns=timeout_s * NS - total,
        rounds=generation["repetitions"],
        estimated_wall_ns=total * generation["repetitions"],
    )


def _dataset(ds, data, case, cfg, tokens, generation, rates, timeout_s):
    sizes = data["lengths"]
    cap = generation["output_limits"].get(ds, generation["max_output_tokens"])
    model_limit = min(case["model"]["max_position_embeddings"], tokens["max_position_embeddings"])
    limit = min(cfg["max_model_len"], model_limit)
    need = [n + cap + cfg["mtp"] for n in sizes]
    required = max(need)
    # Use the repository's existing KV, HBM, topology and step-budget estimator.
    # This service may queue requests. A single longest request must fit, and
    # cache capacity is already estimated at full configured occupancy.
    work = dict(input_tokens=max(sizes), output_tokens=cap, weight=1, batch=1)
    estimate = switch_space.estimate(dict(case, workloads=[work]), cfg)
    budget = _budget(sizes, cap, generation, cfg, rates, timeout_s)
    reasons = list(data["errors"])
    if required > limit:
        reasons.append("context")
    if not estimate["feasible"] and estimate["reason"] not in reasons:
        reasons.append(estimate["reason"])
    if budget["timeout_headroom_ns"] <= 0:
        reasons.append("round_timeout")
    return dict(
        **{k: v for k, v in data.items() if k != "lengths"},
        **budget,
        reasons=reasons,
        count=len(sizes),
        longest_row=need.index(required) + 1,
        max_input_tokens=max(sizes),
        input_tokens=sum(sizes),
        output_limit=cap,
        mtp=cfg["mtp"],
        context_limit=limit,
        required_context=required,
        over_limit=sum(n > limit for n in need),
        over_limit_rows=[i for i, n in enumerate(need, 1) if n > limit],
        over_model_limit=sum(n > model_limit for n in need),
        prefill_over_budget=0
        if case.get("chunked_prefill", True)
        else sum(n > cfg["max_num_batched_tokens"] for n in sizes),
        context_headroom=limit - required,
        minimum_step_budget=switch_space.token_floor(case, cfg, max(sizes)),
        kv_required_gib=estimate.get("kv_required_gib"),
        hbm_headroom_gib=estimate.get("headroom_gib"),
    )


def _arm(plan, name, measured, generation, rates, timeout_s):
    preflight = plan["preflight"]
    role = prep.ROLES[name]
    case, cfg = prep._layout(preflight["profiles"], name)
    tokens = preflight["tokens"][role]
    datasets = {
        ds: _dataset(ds, row, case, cfg, tokens, generation, rates, timeout_s)
        for ds, row in measured[role].items()
    }
    devices = plan["arms"][name]["devices"]
    ns = (
        rates["startup_ns"]
        + rates["release_ns"]
        + sum(r["estimated_wall_ns"] for r in datasets.values())
    )
    return dict(
        tokenizer_sha256=tokens["tokenizer_bundle_sha256"],
        settings_sha256=preflight["settings_sha256"][name],
        devices=devices,
        rates=rates,
        datasets=datasets,
        max_model_len=cfg["max_model_len"],
        max_position_embeddings=tokens["max_position_embeddings"],
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        chunked_prefill=case.get("chunked_prefill", True),
        required_context=max(d["required_context"] for d in datasets.values()),
        over_limit=sum(d["over_limit"] for d in datasets.values()),
        estimated_wall_ns=ns,
        estimated_card_ns=ns * devices,
        required_timeout_s=max(d["required_timeout_s"] for d in datasets.values()),
    )


def _report(plan, price, rates, request, measurements, timeout_s, available_ns):
    report = dict(
        schema=SCHEMA,
        scope="offline_capacity",
        plan_sha256=digest(plan),
        price_sha256=digest(price),
        request_sha256=digest(
            {k: v for k, v in request.items() if k not in ("contract_sha256", "paths")}
        ),
        scripts={
            name: script_id("switch_" + name + ".py")
            for name in (
                "ascend_context",
                "ascend_context_inputs",
                "ascend_public_quality",
                "ascend_templates",
                "ascend_eval",
                "cycle_quality",
                "rewrite_cost",
                "space",
            )
        },
        status="unverifiable",
        reasons=[],
        pending={},
        feasible=False,
        arms={},
        timeout_s=timeout_s,
        required_timeout_s=None,
        available_ns=available_ns,
        estimated_wall_ns=None,
        estimated_card_ns=None,
        required_context=None,
        timing_measured=False,
        quality_measured=False,
        device_requested=False,
        deployment_permitted=False,
    )
    if isinstance(measurements, inputs.Unverified):
        report["reasons"] = [str(measurements)]
        return report
    measured, pending, generation = measurements
    report["pending"] = pending
    if not measured:
        report.update(status="no_runnable_datasets", reasons=["no_runnable_datasets"])
        return report
    arms = {
        name: _arm(plan, name, measured, generation, _rates(rates[name][-1]), timeout_s)
        for name in public.large.ARMS
    }
    wall = sum(a["estimated_wall_ns"] for a in arms.values())
    problems = [
        (name, ds, issue, issue in row["errors"])
        for name, arm in arms.items()
        for ds, row in arm["datasets"].items()
        for issue in row["reasons"]
    ]
    reasons = [f"{name}.{ds}.{issue}" for name, ds, issue, _ in problems]
    if available_ns is not None and wall >= available_ns:
        reasons.append("authorization_window")
    if any(bad for _, _, _, bad in problems):
        status = "unverifiable"
    elif any(reason != "round_timeout" for _, _, reason, _ in problems):
        status = "capacity_exceeded"
    elif reasons:
        status = "insufficient_time"
    else:
        status = "ready_subset" if pending else "ready"
    report.update(
        arms=arms,
        status=status,
        reasons=reasons,
        feasible=not reasons,
        required_context=max(a["required_context"] for a in arms.values()),
        estimated_wall_ns=wall,
        estimated_card_ns=sum(a["estimated_card_ns"] for a in arms.values()),
        required_timeout_s=max(a["required_timeout_s"] for a in arms.values()),
    )
    return report


def inspect_entries(
    entries, request, *, roots, timeout_s, sandbox=None, encoders=None, available_ns=None
):
    """Return one report per priced dispatch entry, encoding each model's questions once."""
    require(
        type(entries) in (tuple, list)
        and entries
        and type(timeout_s) is int
        and timeout_s > 0
        and (available_ns is None or type(available_ns) is int and available_ns >= 0),
        "need priced context entries and valid time limits",
    )
    checked = []
    identities = set()
    for entry in entries:
        plan, price = entry["plan"], entry["price"]
        rates = cost._bindings(plan, price, digest(plan))
        identities.add(digest(plan["preflight"]["tokens"]))
        checked.append((plan, price, rates))
    require(len(identities) == 1, "different tokenizers across reviewed candidates")
    try:
        measurements = inputs.measure(checked[0][0], request, roots, sandbox, encoders)
    except inputs.Unverified as error:
        measurements = error
    return [
        _report(plan, price, rates, request, measurements, timeout_s, available_ns)
        for plan, price, rates in checked
    ]


def inspect_plan(
    plan, request, *, roots, price, timeout_s, sandbox=None, encoders=None, available_ns=None
):
    """Inspect one reviewed configuration before starting a quality lease."""
    return inspect_entries(
        [dict(plan=plan, price=price)],
        request,
        roots=roots,
        timeout_s=timeout_s,
        sandbox=sandbox,
        encoders=encoders,
        available_ns=available_ns,
    )[0]
