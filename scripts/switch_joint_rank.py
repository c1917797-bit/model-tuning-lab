"""Profile-conditioned selection over feasible serving layouts. No device or model imports."""

from __future__ import annotations

import math
from pathlib import Path
import switch_joint_evidence as evidence
import switch_memory
import switch_traffic as traffic
from switch_planner import search
from switch_trial import digest, require
from switch_tuning import calibrate

ROOT = Path(__file__).resolve().parents[1]


def encode(case, cfg, profile):
    """Interactions matter: adding one constant profile column cannot affect an RBF distance."""
    f = profile["features"]

    def log(k):
        return math.log2(1 + cfg[k])

    tp, dp, pp = (log(k) for k in ("tp", "dp", "pp"))
    graph = int(cfg["graph"] > 0)
    chunk = log("prefill_chunk") / 6
    width = log("max_num_batched_tokens") / 12
    vectors = [
        tp,
        dp,
        pp,
        log("batch") / 4,
        log("concurrency") / 4,
        log("max_model_len") / 12,
        log("max_num_seqs") / 4,
        width,
        log("kv_cache_gib") / 4,
        chunk,
        graph,
        log("graph") / 4,
        cfg["mtp"] / 2,
        cfg["gdn"],
        cfg["prefix_cache"],
        f["communication"] * tp,
        f["communication"] * dp,
        f["memory"] * log("kv_cache_gib"),
        f["gap"] * graph,
        f["compute"] * chunk,
        f["compute"] * cfg["gdn"],
        int("operator_sha256" in cfg) * (1 + f["compute"]),
    ]
    context = profile.get("attribution", {}).get("features", {})
    vectors.extend(
        (
            context.get("queue", 0) * log("batch"),
            context.get("launch", 0) * graph,
            context.get("compile", 0) * graph,
            context.get("capacity", 0) * log("kv_cache_gib"),
        )
    )
    for row in traffic.demand(case, cfg):
        scale = math.sqrt(row["weight"])
        vectors.extend(
            [
                scale * row["hit"] * cfg["prefix_cache"],
                scale * math.log2(1 + row["load"]),
                scale * math.log2(1 + row["queue_p95_ms"]) / 10,
            ]
        )
    total = sum(w["weight"] for w in case["workloads"])
    for w in case["workloads"]:
        scale = math.sqrt(w["weight"] / total)
        pre = w["input_tokens"]
        dec = w["output_tokens"]
        rows = math.ceil(w["batch"] / cfg["dp"])
        vectors.extend(
            scale * x
            for x in (
                math.log2(1 + pre / cfg["prefill_chunk"]) / 4,
                math.log2(1 + rows * pre / cfg["max_num_batched_tokens"]) / 4,
                math.log2(1 + dec) * cfg["mtp"] / 12,
                math.log2(rows + 1) * tp * f["communication"] / 5,
                math.log2(pre + dec) * rows / (cfg["kv_cache_gib"] * 64),
                math.log2(rows + 1) * graph / 5,
                math.log2(dec + 1) * dp / 8,
            )
        )
    return vectors


def priority(case, cfg, profile, estimate):
    """Explainable cold-start hypotheses, not predicted gains."""
    ref = case["baseline"]
    changes = sorted(k for k in cfg if ref.get(k) != cfg[k])
    layouts = {"dp", "tp", "pp"}
    mechanisms = len(set(changes) - layouts) + int(bool(set(changes) & layouts))
    f = profile["features"]
    ratio = math.log2(ref["tp"] / cfg["tp"])
    loads = case["workloads"]
    total = sum(w["weight"] for w in loads)
    decode = (
        sum(
            w["weight"] * w["output_tokens"] / (w["input_tokens"] + w["output_tokens"])
            for w in loads
        )
        / total
    )
    fill = sum(w["weight"] * min(1, w["batch"] / cfg["dp"]) for w in loads) / total

    def shift(key):
        return math.log2(cfg[key] / ref[key])

    context = profile.get("attribution", {}).get("features", {})
    offered = traffic.demand(case, cfg)
    hints = {
        "operator_hotspot": 2 * profile["hotspots"][0]["exclusive_fraction"]
        if "operator_sha256" in cfg
        else 0,
        "unused_devices": -0.2 * (1 - estimate["devices"] / case["hardware"]["devices"]),
        "less_collective_work": f["communication"] * (ratio * fill - 0.45 * max(0, shift("pp"))),
        "compute_path": f["compute"]
        * (
            (cfg["gdn"] - ref["gdn"])
            + 0.3 * (1 - decode) * shift("prefill_chunk")
            + decode * (cfg["mtp"] - ref["mtp"])
        ),
        "memory_pressure": f["memory"]
        * (
            min(1, estimate["headroom_gib"] / case["hardware"]["hbm_gib"])
            - 0.4 * shift("prefill_chunk")
            - 0.2 * shift("max_num_batched_tokens")
        ),
        "dispatch_hypothesis": f["gap"]
        * (int(bool(cfg["graph"])) - int(bool(ref["graph"])) + 0.2 * shift("max_num_seqs")),
        "change_penalty": -0.12 * max(0, mechanisms - 1),
        "traffic": sum(
            r["weight"]
            * (
                r["hit"] * (cfg["prefix_cache"] - ref["prefix_cache"])
                - 0.25 * max(0, r["load"] - 1)
                - 0.05 * math.log2(1 + r["queue_p95_ms"])
            )
            for r in offered
        ),
        "host_and_capacity": (
            context.get("queue", 0) * shift("concurrency")
            + (context.get("launch", 0) - context.get("compile", 0)) * (cfg["graph"] - ref["graph"])
            - context.get("capacity", 0) * (shift("kv_cache_gib") + shift("max_num_seqs"))
        ),
    }
    return dict(
        changes=changes, primary_mechanisms=mechanisms, hints=hints, heuristic=sum(hints.values())
    )


def prepare(case, space, profile, policy, *, root=ROOT, before=None):
    evidence.validate_policy(case, profile, policy)
    pool, estimates = list(space["candidates"]), list(space["estimates"])
    if "operator_sha256" in policy:
        require(
            profile["dominant"] == "compute" and evidence.identity(policy["operator_sha256"]),
            "invalid operator treatment",
        )
        pool.append(dict(case["baseline"], operator_sha256=policy["operator_sha256"]))
        estimates.append(space["baseline_estimate"])
    targets = [evidence.memory_target(case, policy, profile, c) for c in pool]
    memory = switch_memory.recommend_many(
        targets, root=root, before=before, costs=[policy["cost"]] * len(pool), noise=policy["noise"]
    )
    links = {}
    if policy.get("allow_transfer") is True:
        import switch_joint_transfer

        links = switch_joint_transfer.priors(root, case, policy, profile, pool, before=before)
    items = {}
    for cfg, est, m in zip(pool, estimates, memory):
        if policy["same_device_count"] and est["devices"] != space["baseline_estimate"]["devices"]:
            continue
        key = digest(cfg)
        items[key] = dict(
            candidate=key,
            settings=cfg,
            estimate=est,
            memory=m,
            transfer=links.get(key) if not m["evidence"] else None,
            card_seconds=traffic.cost(case, cfg, policy["repeats"]),
            **priority(case, cfg, profile, est),
        )
    require(
        len({digest(c) for c in pool}) == len(pool) == len(estimates),
        "duplicate or incomplete enumeration",
    )
    return items


def select(case, items, profile, policy, rows):
    remaining = policy["budget"] - len(rows)
    require(remaining >= 0, "joint budget exceeded")
    seen = {r["candidate"] for r in rows}
    held = {k: v["memory"]["reasons"] for k, v in items.items() if v["memory"]["route"] == "avoid"}
    options = [v for k, v in items.items() if k not in seen and k not in held]
    price = case.get("price")
    spent = [] if price is None else [items[r["candidate"]]["card_seconds"] for r in rows]
    seconds = None

    def affordable(*trials):
        # Use the same sum for a proposed pair and its later prefix replay.
        charges = [*spent, *(v["card_seconds"] for v in trials)]
        return math.fsum(charges) <= price["card_seconds"]

    if price is not None:
        seconds = price["card_seconds"] - math.fsum(spent)
        feasible = [v for v in options if affordable(v)]
        if options and not feasible:
            remaining = 0
        options = feasible
    common = dict(
        remaining=remaining,
        estimated_card_seconds_left=seconds,
        held=held,
        deployment_permitted=False,
        device_requested=False,
    )
    if any(r["hard_failures"] for r in rows):
        return dict(**common, action="quality_review")
    if profile["dominant"] == "unknown":
        return dict(**common, action="profile_review")
    if not remaining or not options:
        return dict(**common, action="budget_review" if not remaining else "no_candidate")

    def cold(item):
        m = item["memory"]
        bound = (
            m["net_lower"]
            if m["route"] == "probe"
            else (item["transfer"] or {}).get("net_lower", 0)
        )
        return (bound > 0, bound, item["heuristic"], -item["primary_mechanisms"], item["candidate"])

    options.sort(key=cold, reverse=True)
    # Bound the O(k^2) lookahead. Include diverse layouts even with many local variants.
    shortlist = []
    layouts = set()
    for item in options:
        layout = tuple(item["settings"][k] for k in ("tp", "dp", "pp"))
        if layout not in layouts and len(shortlist) < 6:
            layouts.add(layout)
            shortlist.append(item)
    shortlist = (shortlist + [x for x in options if x not in shortlist])[:12]
    shortlist.sort(key=cold, reverse=True)
    method = "profile_seed"
    if len(rows) >= 2:
        x = [encode(case, items[r["candidate"]]["settings"], profile) for r in rows]
        q = [encode(case, i["settings"], profile) for i in shortlist]
        # A first trial can consume the entire card budget even when two slots
        # remain. Exclude only the continuations it cannot actually fund.
        successors = None
        method = "two" if remaining >= 2 and len(q) >= 2 else "one"
        if price is not None:
            successors = [
                [remaining >= 2 and i != j and affordable(a, b) for j, b in enumerate(shortlist)]
                for i, a in enumerate(shortlist)
            ]
            if not any(map(any, successors)):
                method = "one"
        ranked = search(x, [r["margins"] for r in rows], q, successors=successors)
        shortlist = [
            dict(shortlist[r["index"]], one=r["one"], two=r["two"], predicted_margins=r["margins"])
            for r in ranked
        ]
        shortlist.sort(key=lambda i: (round(i[method], 2), cold(i), i[method]), reverse=True)
    chosen = shortlist[0]
    request = dict(
        step=len(rows),
        policy_sha256=digest(policy),
        case_sha256=digest(case),
        previous=[dict(identity=r["evidence"], content=r["content_sha256"]) for r in rows],
        candidate=chosen["candidate"],
        control=case["baseline"],
        treatment=chosen["settings"],
        primary_mechanisms=chosen["primary_mechanisms"],
        attribution="joint-only" if chosen["primary_mechanisms"] > 1 else "single-mechanism",
        deployment_permitted=False,
        device_requested=False,
    )
    # Pin the prior before collecting the target measurement. A later adoption
    # cannot retroactively enter calibration just because the top layout stayed put.
    if chosen["transfer"] or chosen["memory"]["evidence"]:
        request["prior_sha256"] = digest(chosen["transfer"] or chosen["memory"])
    return dict(**common, action="screen", method=method, request=request, ranking=shortlist)


def plan(case, space, profile, policy, receipts=(), *, root=ROOT, before=None):
    """Reconstruct every prefix and reject selection, workload and proof drift."""
    require(len(receipts) <= policy["budget"], "joint budget exceeded")
    items = prepare(case, space, profile, policy, root=root, before=before)
    seen = set()
    past = {r["evidence"] for v in items.values() for r in v["memory"]["evidence"]}
    past.update(h for v in items.values() if v["transfer"] for h in v["transfer"]["evidence"])
    rows = []
    requests = []
    for receipt in receipts:
        step = select(case, items, profile, policy, rows)
        require(step["action"] == "screen", "no further trial permitted")
        req = step["request"]
        row = evidence.verify(case, policy, req, receipt, seen)
        require(row["evidence"] not in past, "already included in prior")
        item = items[row["candidate"]]
        prior = item["memory"]
        link = item["transfer"]
        if link:
            require(not prior["evidence"], "ambiguous exact and transfer prior")
            prior = dict(
                posterior=link["posterior"],
                sd=link["sd"],
                route="probe",
                evidence=[dict(id=k) for k in link["ids"]],
            )
        fit = calibrate(row, prior, policy["noise"], policy["cost"])
        if link:
            fit.update(
                prior_kind="cross_model", prior_sd=link["sd"], prior_evidence=link["evidence"]
            )
        row["calibration"] = fit
        rows.append(row)
        requests.append(req)
    eligible = [r for r in rows if r["screening_pass"]]
    return dict(
        decision=select(case, items, profile, policy, rows),
        observations=rows,
        requests=requests,
        best_screened=max(eligible, key=lambda r: r["gain"])["candidate"] if eligible else None,
        scope=policy["scope"],
        deployment_permitted=False,
        device_requested=False,
    )
