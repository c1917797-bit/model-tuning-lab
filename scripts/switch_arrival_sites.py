"""Bind an arrival witness to observed gate launches without pooling competing shapes."""

from collections import Counter, defaultdict

import switch_chain_bounds as paths
import switch_codegen
import switch_rewrite_chain as chain
import switch_rewrite_sites as sites
from switch_trial import digest, require, script_id

IDENTITY = ("sha256", "line", "shape", "dtype")


def _key(row):
    return digest([row[k] for k in IDENTITY])


def _bounds(nodes, labels, result):
    # Keep every competing chain and all clock errors. Only change which
    # durations would be removed by replacing this specific implementation.
    rows = [dict(n, label=labels.get(n["id"])) for n in nodes]
    keys = sorted(set(labels.values()))
    if len(keys) > 32:
        return None
    return paths.analyze(rows, result["span_ns"], error_ns=result["error_ns"], labels=keys)[
        "by_label"
    ]


def project(tracker, batch, devices, metadata, nodes, result, ordinal):
    """Validate the entire activation first, including warmup and non-witness slots."""
    doc = batch["arrival_path"]
    group = dict(execution=batch["arrival_steps"])
    calls = doc["site_calls"]
    rows, _ = tracker.verify(group, doc, devices, metadata, calls)
    hosts = {h["id"]: h for h in doc["host"]}
    selected = {n["id"] for n in nodes}
    included, labels, exclusive = [], {}, {}
    work = Counter()
    for call, row in zip(calls, rows):
        launch = call["launch_id"]
        ids = set(call["device_ids"])
        step = group["execution"]["ranks"][row["rank"]]["steps"][row["step"]]
        slots = sorted(s[0] for s in step["slots"])
        require(hosts[launch]["slots"] == slots, "different launch and gate slots")
        if ids.isdisjoint(selected):
            continue
        require(ids <= selected and launch in selected, "partial gate on arrival path")
        labels.update(dict.fromkeys(ids, _key(row)))
        if len(slots) == 1:
            exclusive.update(dict.fromkeys(ids, _key(row)))
        worker = group["execution"]["ranks"][row["rank"]]
        work[worker["stage"], worker["lane"], tuple(map(tuple, step["slots"])), _key(row)] += 1
        included.append(dict(row, shared=len(slots) > 1))
    capture = dict(
        site_coverage=sites.coverage(group, rows),
        signatures={_key(row): (tuple(row["shape"]), row["dtype"]) for row in rows},
        split=all(row["execution"] == "split" for row in rows),
    )
    if result is None:
        return capture
    # Placement comes from the independently verified scheduler. Never
    # infer the set of expected lanes from the subset of calls we observed.
    ranks = group["execution"]["ranks"]
    expected = {
        (r["rank"], i)
        for r in ranks
        for i, step in enumerate(r["steps"])
        if any(slot == ordinal and count for slot, count, *_ in step["slots"])
    }
    lanes = {k for k, _ in expected}
    owners = {ranks[k]["replica"] for k in lanes}
    require(len(owners) == 1, "arrival slot needs one DP owner")
    owner = owners.pop()
    require(
        lanes == {r["rank"] for r in ranks if r["replica"] == owner}, "incomplete arrival replica"
    )
    bounds = _bounds(nodes, labels, result)
    return dict(
        **capture,
        sites=included,
        replica=owner,
        work=work,
        lanes=lanes,
        steps_complete=expected == {(s["rank"], s["step"]) for s in included},
        bounds=bounds,
        exclusive=bounds if labels == exclusive else _bounds(nodes, exclusive, result),
    )


def _panel(samples, arm, warmup=None):
    captures = [s["calls"] for s in samples]
    coverage = sites.coverage_summary(captures)
    checked = [warmup, *captures] if warmup is not None else captures
    signatures = {k: v for c in checked for k, v in c["signatures"].items()}
    width = len(signatures)
    complete = width <= 32 and all(c["bounds"] is not None for c in captures)
    ttft = arm["span_ns"] + sum(arm["client_wait_ns"])
    records = defaultdict(list)
    by_round = []
    for capture in captures:
        ranks = defaultdict(list)
        for row in capture["sites"]:
            key = _key(row)
            records[key].append(row)
            ranks[key].append(row["rank"])
        by_round.append(ranks)

    summaries = []
    for key, rows in sorted(records.items()):
        site = {k: rows[0][k] for k in IDENTITY}
        site.update(
            label=sites.LABEL,
            path="@model",
            ranks=len({r["rank"] for r in rows}),
            calls=len(rows),
            calls_per_round=[len(r.get(key, ())) for r in by_round],
            all_lanes=all(set(r.get(key, ())) == c["lanes"] for r, c in zip(by_round, captures)),
            task_segments=sum(r["segments"] for r in rows),
            shared_calls=sum(r["shared"] for r in rows),
            phases=dict(Counter(r["phase"] for r in rows)),
            executions=dict(Counter(r["execution"] for r in rows)),
        )
        if complete:
            empty = dict.fromkeys(chain.FIELDS, 0)
            bounds = [c["bounds"].get(key, empty) for c in captures]
            private = [c["exclusive"].get(key, empty) for c in captures]
            total = {field: sum(r[field] for r in bounds) for field in chain.FIELDS}
            site.update(
                **total,
                rounds=bounds,
                exclusive_rounds=private,
                exclusive_removable_lower_ns=sum(r["removable_lower_ns"] for r in private),
                critical_fraction=total["lower_ns"] / arm["span_ns"],
                critical_fraction_max=total["upper_ns"] / arm["span_ns"],
                ttft_fraction=total["lower_ns"] / ttft,
                ttft_fraction_max=total["upper_ns"] / ttft,
            )
        summaries.append(site)
    blocked = []
    if not coverage["complete"] or (warmup and not sites.coverage_summary([warmup])["complete"]):
        blocked.append("incomplete_rank_step_coverage")
    if any(not c["steps_complete"] for c in captures):
        blocked.append("need_every_rank_on_path")
    if any(not c["split"] for c in checked):
        blocked.append("already_fused_or_mixed")
    if arm["dominant"] != "compute":
        blocked.append("review_configuration_or_clocks")
    if any(s["shared_calls"] for s in summaries):
        blocked.append("shared_request_step")
    if any(
        not switch_codegen.supports_silu_mul_shape(list(shape))
        or dtype not in switch_codegen.TOLERANCES
        for shape, dtype in signatures.values()
    ):
        blocked.append("unsupported_signature")

    primary = _primary(summaries, samples) if complete else None
    if primary is None:
        blocked.append("need_single_signature")
    else:
        focus = summaries[primary]
        if not focus["all_lanes"]:
            blocked.append("need_every_rank_for_signature")
        if any(not r["removable_lower_ns"] for r in focus["exclusive_rounds"]):
            blocked.append("masked_or_uncertain")
        elif any(
            r["removable_lower_ns"] <= s["chain"]["unattributed_upper_ns"]
            for r, s in zip(focus["exclusive_rounds"], samples)
        ):
            blocked.append("unexplained_time_dominates")
    return dict(
        coverage=coverage,
        path_replicas=[c["replica"] for c in captures],
        participating_ranks=[len(c["lanes"]) for c in captures],
        other_calls=coverage["calls"] - sum(len(c["sites"]) for c in captures),
        signature_count=width,
        bounds_complete=complete,
        sites=summaries,
        primary_index=primary,
        blockers=blocked,
    )


def _primary(rows, samples):
    """For multiple shapes, require the same unambiguous winner on every repeat."""
    if len(rows) == 1:
        return 0
    if not rows:
        return None
    winner = None
    for j, sample in enumerate(samples):
        chain = sample["chain"]
        lower = [s["exclusive_rounds"][j]["removable_lower_ns"] for s in rows]
        first = max(range(len(rows)), key=lower.__getitem__)
        if winner is not None and first != winner:
            return None
        # A rival may win after clock correction. Include all unexplained
        # time and never credit an off-path signature with any speedup.
        others = [s["rounds"][j] for i, s in enumerate(rows) if i != first]
        rival = max(min(r["upper_ns"], r["removable_ns"] + 2 * chain["error_ns"]) for r in others)
        if lower[first] <= rival + chain["unattributed_upper_ns"]:
            return None
        winner = first
    return winner


def _region(graph, native):
    """Resolve the observed value even when an existing cover beats generation."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    matches = []
    for node in nodes.values():
        if node["op"] != "mul" or node["line"] != native["line"]:
            continue
        silu = nodes.get(node["inputs"][0])
        if (
            silu
            and silu["op"] == "silu"
            and silu["line"] == native["line"]
            and silu["shape"] == node["shape"] == native["shape"]
        ):
            matches.append(node["id"])
    require(
        graph["dtype"] == native["dtype"] and len(matches) == 1,
        "selected graph region differs from observed arrival site",
    )
    return matches[0]


def _generate(native, source, catalog, out, synthetic, fallback):
    import switch_graph
    import switch_joint
    import switch_patch
    from switch_p0 import save

    graph = switch_graph.analyze(source, catalog)
    require(graph["source_sha256"] == native["sha256"], "runtime source changed")
    region = _region(graph, native)
    result = dict(
        catalog_sha256=digest(catalog),
        selection=graph.get("plan"),
        deployment_permitted=False,
    )
    if graph["plan"] and not graph["gaps"]:
        return dict(result, action="review_existing_cover")
    tasks = graph["generation_tasks"]
    if not graph["plan"] or len(graph["gaps"]) != 1 or len(tasks) != 1:
        return dict(result, action="review_graph_or_layout")
    chosen = tasks[0]
    require(
        chosen["kind"] == sites.LABEL
        and chosen["node"] == region
        and chosen["shape"] == native["shape"]
        and chosen["dtype"] == native["dtype"],
        "selected graph region differs from observed arrival site",
    )
    fixture = synthetic and chosen == switch_patch.TASK and native["sha256"] == switch_patch.SOURCE
    require(not fallback or fixture, "partial coverage requires the verified CPU fixture")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "graph.json", graph)
    result.update(owner="ascend-operator-optimization", source_map_required=False)
    generated = switch_joint.generate_gate(out, graph, chosen, result, None, fixture=fixture)
    if fallback:
        import switch_arrival_fallback

        proof = switch_arrival_fallback.check(out / "delivery", fallback)
        require(
            proof["archive_sha256"] == generated["patch"]["archive_sha256"],
            "different CPU delivery",
        )
        generated["fallback_check"] = proof
    return generated


def _handoff(report, arms, reduction, matched):
    """A replacement bottleneck can be visible even at unchanged end-to-end TTFT."""
    from switch_rewrite_diagnosis import AXES

    trend = report["change"]
    after = trend["after"]
    valid = bool(
        matched
        and not report.get("cache_alignment", {}).get("reason")
        and trend["shift"]
        and trend["before"] == "compute"
        and after in AXES
        and min(reduction) > 0
        and min(trend["family_delta_lower_ns"]) > 0
        and all(
            set(panel["blockers"])
            <= {
                "already_fused_or_mixed",
                "review_configuration_or_clocks",
                "masked_or_uncertain",
                "unexplained_time_dominates",
            }
            for panel in arms.values()
        )
    )
    return dict(
        repeated_shift=valid,
        gate_drop_lower_ns=reduction if matched else None,
        next_family=after if valid else None,
        inspect_axes=AXES[after] if valid else [],
        causal=False,
        speedup_proven=False,
    )


def _fallbacks(native, samples, warmup, synthetic):
    """A single-shape proposal must account for *every* other observed call."""
    import switch_patch
    import switch_arrival_fallback

    captures = [s["calls"] for rows in samples.values() for s in rows] + list(warmup.values())
    other = {sig for c in captures for k, sig in c["signatures"].items() if k != _key(native)}
    if not other:
        return []
    if not (
        synthetic
        and native["sha256"] == switch_patch.SOURCE
        and native["shape"] == switch_patch.TASK["shape"]
        and native["dtype"] == switch_patch.TASK["dtype"]
        and all(dtype == native["dtype"] for _, dtype in other)
    ):
        return None
    shapes = [list(shape) for shape, _ in sorted(other)]
    try:
        switch_arrival_fallback._sizes(shapes)
    except ValueError:
        return None
    return shapes


def review(samples, report, source, catalog, out, *, warmup):
    """Separate the native replacement opportunity from evidence for a regression."""
    report["scripts"].update(
        {
            name: script_id("switch_" + name + ".py")
            for name in (
                "arrival_sites",
                "arrival_fallback",
                "rewrite_sites",
                "graph",
                "codegen",
                "joint",
                "patch",
            )
        }
    )
    arms = {k: _panel(v, report["arms"][k], warmup[k]) for k, v in samples.items()}
    a, b = arms["control"], arms["treatment"]
    reasons = {k: v["blockers"] for k, v in arms.items() if v["blockers"]}
    if report["cache_alignment"]["reason"]:
        reasons["cache"] = [report["cache_alignment"]["reason"]]
    growth = drop = fallback = None
    pairs = list(zip(samples["control"], samples["treatment"]))
    matched = False
    if all(x["primary_index"] is not None for x in (a, b)):
        left, right = [p["sites"][p["primary_index"]] for p in (a, b)]
        if _key(left) != _key(right):
            reasons["pair"] = ["different_signatures"]
        else:
            matched = all(x["calls"]["work"] == y["calls"]["work"] for x, y in pairs)
            if not matched:
                reasons["pair"] = ["different_gate_work"]
            else:
                growth = [
                    y["lower_ns"] - x["upper_ns"] - row["chain"]["unattributed_upper_ns"]
                    for x, y, row in zip(left["rounds"], right["rounds"], samples["control"])
                ]
                drop = [
                    x["lower_ns"] - y["upper_ns"] - row["chain"]["unattributed_upper_ns"]
                    for x, y, row in zip(left["rounds"], right["rounds"], samples["treatment"])
                ]
                fallback = _fallbacks(left, samples, warmup, report["synthetic"])
                if fallback is None:
                    reasons["pair"] = ["unverified_fallback"]
    eligible = not reasons and growth is not None
    handoff = _handoff(report, arms, drop, matched)
    result = dict(
        schema="switch-arrival-site-review/v2",
        scope="offline_review_only",
        arms=arms,
        blockers=reasons,
        site_delta_lower_ns=growth,
        repeated_site_growth=bool(
            eligible and min(growth) > 0 and report["change"]["action"] == "review_settings"
        ),
        generation_screen_pass=eligible,
        automatic_patch=False,
        speedup_proven=False,
        fallback_shapes=fallback,
        handoff=handoff,
        action="review_native_cover"
        if eligible
        else (
            "inspect_replacement_bottleneck"
            if handoff["repeated_shift"]
            else "review_configuration_or_evidence"
        ),
    )
    if eligible and catalog is not None:
        result["operator"] = _generate(left, source, catalog, out, report["synthetic"], fallback)
        result["action"] = result["operator"]["action"]
    return result
