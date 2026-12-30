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


def project(tracker, batch, devices, metadata, nodes, result):
    """Validate the entire activation first, including warmup and non-witness slots."""
    doc = batch["arrival_path"]
    group = dict(execution=batch["arrival_steps"])
    calls = doc["site_calls"]
    rows, _ = tracker.verify(group, doc, devices, metadata, calls)
    hosts = {h["id"]: h for h in doc["host"]}
    selected = {n["id"] for n in nodes}
    included, labels = [], {}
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
        included.append(dict(row, shared=len(slots) > 1))
    if result is None:
        return None
    return dict(
        sites=included,
        site_coverage=sites.coverage(group, rows),
        expected_ranks=len(group["execution"]["ranks"]),
        signatures={_key(row) for row in rows},
        split=all(row["execution"] == "split" for row in rows),
        bounds=_bounds(nodes, labels, result),
    )


def _panel(samples, arm):
    captures = [s["calls"] for s in samples]
    coverage = sites.coverage_summary(captures)
    records = defaultdict(list)
    repetitions = []
    for capture in captures:
        counts = Counter()
        for row in capture["sites"]:
            key = _key(row)
            records[key].append(row)
            counts[key] += 1
        repetitions.append(counts)
    width = len(set().union(*(c["signatures"] for c in captures)))
    complete = width <= 32 and all(c["bounds"] is not None for c in captures)
    ttft = arm["span_ns"] + sum(arm["client_wait_ns"])
    summaries = []
    for key, rows in sorted(records.items()):
        site = {k: rows[0][k] for k in IDENTITY}
        counts = [r[key] for r in repetitions]
        site.update(
            label=sites.LABEL,
            path="@model",
            ranks=len({r["rank"] for r in rows}),
            calls=len(rows),
            calls_per_round=counts,
            task_segments=sum(r["segments"] for r in rows),
            shared_calls=sum(r["shared"] for r in rows),
            phases=dict(Counter(r["phase"] for r in rows)),
            executions=dict(Counter(r["execution"] for r in rows)),
        )
        if complete:
            bounds = [c["bounds"].get(key, dict.fromkeys(chain.FIELDS, 0)) for c in captures]
            total = {field: sum(r[field] for r in bounds) for field in chain.FIELDS}
            site.update(
                **total,
                rounds=bounds,
                critical_fraction=total["lower_ns"] / arm["span_ns"],
                critical_fraction_max=total["upper_ns"] / arm["span_ns"],
                ttft_fraction=total["lower_ns"] / ttft,
                ttft_fraction_max=total["upper_ns"] / ttft,
            )
        summaries.append(site)
    blocked = []
    if not coverage["complete"]:
        blocked.append("incomplete_rank_step_coverage")
    if not complete or width != 1 or len(records) != 1:
        blocked.append("need_single_signature")
    if any(not c["split"] for c in captures):
        blocked.append("already_fused_or_mixed")
    if arm["dominant"] != "compute":
        blocked.append("review_configuration_or_clocks")
    if any(s["shared_calls"] for s in summaries):
        blocked.append("shared_request_step")
    if any(len({s["rank"] for s in c["sites"]}) != c["expected_ranks"] for c in captures):
        blocked.append("need_every_rank_on_path")
    if not complete or any(not s["removable_lower_ns"] for row in summaries for s in row["rounds"]):
        blocked.append("masked_or_uncertain")
    elif any(
        bound["removable_lower_ns"] <= sample["chain"]["unattributed_upper_ns"]
        for row in summaries
        for sample, bound in zip(samples, row["rounds"])
    ):
        blocked.append("unexplained_time_dominates")
    if any(
        not switch_codegen.supports_silu_mul_shape(s["shape"])
        or s["dtype"] not in switch_codegen.TOLERANCES
        for s in summaries
    ):
        blocked.append("unsupported_signature")
    return dict(
        coverage=coverage,
        signature_count=width,
        bounds_complete=complete,
        sites=summaries,
        blockers=blocked,
    )


def _generate(native, source, catalog, out, synthetic):
    import switch_graph
    import switch_joint
    import switch_patch
    from switch_p0 import save

    graph = switch_graph.analyze(source, catalog)
    require(graph["source_sha256"] == native["sha256"], "runtime source changed")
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
    node = next(n for n in graph["nodes"] if n["id"] == chosen["node"])
    require(
        chosen["kind"] == sites.LABEL
        and node["line"] == native["line"]
        and chosen["shape"] == native["shape"]
        and chosen["dtype"] == native["dtype"],
        "selected graph region differs from observed arrival site",
    )
    fixture = synthetic and chosen == switch_patch.TASK and native["sha256"] == switch_patch.SOURCE
    out.mkdir(parents=True, exist_ok=False)
    save(out / "graph.json", graph)
    result.update(owner="ascend-operator-optimization", source_map_required=False)
    return switch_joint.generate_gate(out, graph, chosen, result, None, fixture=fixture)


def review(samples, report, source, catalog, out):
    """Separate the native replacement opportunity from evidence for a regression."""
    report["scripts"].update(
        {
            name: script_id("switch_" + name + ".py")
            for name in ("arrival_sites", "rewrite_sites", "graph", "codegen", "joint", "patch")
        }
    )
    arms = {k: _panel(v, report["arms"][k]) for k, v in samples.items()}
    a, b = arms["control"], arms["treatment"]
    reasons = {k: v["blockers"] for k, v in arms.items() if v["blockers"]}
    growth = None
    if all(len(x["sites"]) == 1 and x["bounds_complete"] for x in (a, b)):
        left, right = a["sites"][0], b["sites"][0]
        if _key(left) != _key(right):
            reasons["pair"] = ["different_signatures"]
        else:
            growth = [
                y["lower_ns"] - x["upper_ns"] - row["chain"]["unattributed_upper_ns"]
                for x, y, row in zip(left["rounds"], right["rounds"], samples["control"])
            ]
    eligible = not reasons and growth is not None
    result = dict(
        schema="switch-arrival-site-review/v1",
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
        action="review_native_cover" if eligible else "review_configuration_or_evidence",
    )
    if eligible and catalog is not None:
        result["operator"] = _generate(left, source, catalog, out, report["synthetic"])
        result["action"] = result["operator"]["action"]
    return result
