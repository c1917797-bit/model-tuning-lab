"""Separate device exposure from supplied host and device dependency evidence."""

from collections import Counter, defaultdict
import math

import switch_attribution
import switch_profile
import switch_rewrite_chain as chain
import switch_rewrite_exposure as exposure
import switch_rewrite_sites as sites
from switch_rewrite_budget import control_pin
from switch_rewrite_preflight import _layout
from switch_rewrite_metrics import CONTROL
from switch_trial import digest, require

FAMILIES = switch_profile.KINDS
AXES = {
    "communication": ["tp", "dp", "pp"],
    "compute": ["prefill_chunk", "max_num_batched_tokens", "mtp"],
    "memory": ["kv_cache_gib", "max_num_seqs", "prefill_chunk", "max_num_batched_tokens"],
    "schedule": ["prefill_chunk", "max_num_batched_tokens"],
    "launch": ["graph"],
    "compile": ["graph"],
    "queue": ["max_num_seqs", "concurrency", "dp"],
    "sync": ["tp", "dp", "pp"],
    "capacity": ["kv_cache_gib", "max_num_seqs", "max_num_batched_tokens", "graph", "tp", "pp"],
    "unknown": [],
}


def _leader(buckets, error):
    ranked = sorted(((buckets[k + "_ns"], v) for k, v in FAMILIES.items()), reverse=True)
    (value, name), (other, _) = ranked[:2]
    # Even assigning ALL the unresolved wall time to the runner-up must
    # leave the same winner. Compare the lower bound with its complement.
    if value - error <= other + error or value - error <= sum(buckets.values()) // 2:
        return "unknown"
    return name


def _hotspots(view, samples):
    signatures = defaultdict(set)
    ranks = defaultdict(Counter)
    for group in samples:
        for family, label, rank, meta in group["signatures"]:
            key = family if family in FAMILIES else "unknown", label
            sig = meta["canonical_label"], tuple(meta["shape"] or []), meta["dtype"]
            signatures[key].add(sig)
            ranks[key][rank] += 1
    result = []
    for hot in view["hotspots"]:
        key = hot["family"], hot["name"]
        require(sum(ranks[key].values()) == hot["calls"], "incomplete device task metadata")
        known = signatures[key]
        label, shape, dtype = next(iter(known)) if len(known) == 1 else (key[1], None, None)
        result.append(
            dict(
                family=FAMILIES.get(key[0], "unknown"),
                label=label,
                shape=list(shape) if shape else None,
                dtype=dtype,
                signature_count=len(known),
                ranks=len(ranks[key]),
                task_segments=[ranks[key][i] for i in range(len(view["ranks"]))],
                calls=hot["calls"],
                task_sum_ns=hot["task_sum_ns"],
                label_only_ns=hot["label_only_ns"],
                exclusive_ns=hot["exclusive_ns"],
                exclusive_fraction=hot["exclusive_ns"] / view["wall_ns"],
                tp_solo_tail_ns=hot["tp_solo_tail_ns"],
            )
        )
    return result


def summarize(samples):
    view = exposure.aggregate(s["view"] for s in samples)
    error = sum(s["uncertainty_ns"] for s in samples)
    leader = _leader(view["buckets"], error)
    workers = [_leader(r["buckets"], error) for r in view["ranks"] if sum(r["buckets"].values())]
    if view["has_unknown"] or not workers or any(k != leader for k in workers):
        leader = "unknown"
    result = dict(
        dominant=leader,
        uncertainty_ns=error,
        exposure=view,
        rank_leaders=workers,
        hotspots=_hotspots(view, samples),
    )
    if any("chain" in s for s in samples):
        require(all("chain" in s for s in samples), "partial dependency coverage")
        joined = chain.aggregate(samples)
        require(joined["span_ns"] == view["wall_ns"], "different chain and group windows")
        result.update(chain=joined, device_dominant=leader, dominant=joined["dominant"])
        if "sites" in samples[0]:
            result["runtime_sites"] = sites.summary(samples, joined)
            result["site_coverage"] = sites.coverage_summary(samples)
        if "allocations" in samples[0]:
            waits = [w for s in samples for w in s["allocations"]]
            result["allocation"] = dict(
                count=len(waits),
                rank_count=len({w["rank"] for w in waits}),
                max_shortfall_bytes=max((w["shortfall_bytes"] for w in waits), default=0),
                task_sum_ns=sum(w["wait_ns"] for w in waits),
                critical_lower_ns=joined["by_kind"]["capacity"]["lower_ns"],
                critical_upper_ns=joined["by_kind"]["capacity"]["upper_ns"],
            )
    return result


def change(first, second):
    a = first["exposure"]
    b = second["exposure"]
    deltas = {k: b["buckets"][k] - v for k, v in a["buckets"].items()}
    require(sum(deltas.values()) == b["wall_ns"] - a["wall_ns"], "lost time in paired profile")
    before, after = first["dominant"], second["dominant"]
    prior, current = _work(a), _work(b)
    return dict(
        before=before,
        after=after,
        wall_delta_ns=deltas,
        work_fraction_delta={
            k: None if value is None or prior[k] is None else value - prior[k]
            for k, value in current.items()
        },
        bucket_error_ns=first["uncertainty_ns"] + second["uncertainty_ns"],
        shift=None if "unknown" in (before, after) else before != after,
        review_axes=AXES[after],
        needs_dag=after == "compute" and "chain" not in second,
        **(
            {"chain_delta": chain.compare(first["chain"], second["chain"])}
            if "chain" in first
            else {}
        ),
        speedup_proven=False,
        automatic_patch=False,
    )


def sources(entries, summary, model):
    """Check declared static sites. No linked dependency chain, no critical fraction."""
    require(type(entries) is list, "source list required")
    if not entries:
        return []
    hot = summary["hotspots"]
    counts = Counter(r["label"] for r in hot)
    tasks = {
        r["label"]: r
        for r in hot
        if counts[r["label"]] == 1 and r["family"] == "compute" and r["shape"] and r["dtype"]
    }
    for entry in entries:
        require(
            type(entry) is dict and entry.get("path") == "@model" and entry.get("label") in tasks,
            "ambiguous or unbound source",
        )
    mapping = switch_attribution._sources(
        entries,
        tasks,
        {k: v["calls"] for k, v in tasks.items()},
        Counter(),
        summary["exposure"]["wall_ns"],
        model_path=model,
    )
    for row in mapping:
        row.update(critical_fraction=None, verified_static_site=True, runtime_call_proven=False)
        # A matched event label is still not sufficient to link a Python site dynamically.
        graph = summary.get("chain")
        if graph and row["label"] in graph["by_label"]:
            stats = graph["by_label"][row["label"]]
            row["device_label_fraction"] = [
                stats[k] / graph["span_ns"] for k in ("lower_ns", "upper_ns")
            ]
            row["device_label_removable_ns"] = stats["removable_ns"]
    return mapping


def _signature(row):
    view = row["exposure"]
    if "chain" in row:
        fractions = chain.features(row)
        return dict(gap=0.0, **{k: fractions[k] for k in FAMILIES.values()})
    b = view["buckets"]
    wall = view["wall_ns"]
    return dict(
        compute=b["compute_ns"] / wall,
        communication=b["comm_ns"] / wall,
        memory=b["dma_ns"] / wall,
        # No host event DAG. Do not reinterpret a device blank as CPU launch work.
        gap=0.0,
    )


def _work(view):
    """Pool counts before forming fractions. A missing opportunity has no measured rate."""
    counts = view["logical_work"]

    def total(key):
        return sum(c[key] for c in counts.values())

    inputs = total("prefill_tokens")
    scheduled = total("decode_scheduled_tokens")
    committed = total("decode_committed_tokens")
    drafts = total("draft_tokens")
    return dict(
        continued_input=total("continued_prefill_tokens") / inputs if inputs else None,
        mixed_decode=counts["mixed"]["decode_scheduled_tokens"] / scheduled if scheduled else None,
        # A stop can truncate a speculative burst. This is not a rejection probability.
        uncommitted_decode=(scheduled - committed) / scheduled if drafts else None,
    )


def _context(row):
    view = row["exposure"]
    wall = view["wall_ns"]
    parts = view["phases"]
    return dict(
        **_signature(row),
        **({"chain": chain.features(row)} if "chain" in row else {}),
        prefill_compute=parts["prefill"]["buckets"]["compute_ns"] / wall,
        decode_compute=parts["decode"]["buckets"]["compute_ns"] / wall,
        mixed=sum(parts["mixed"]["buckets"].values()) / wall,
        work=_work(view),
        communication_tail=(view["tp_solo_tail"] or {}).get("comm_ns", 0) / wall,
        coverage_error=min(1.0, row["uncertainty_ns"] / wall),
    )


def planning(case, plan, data):
    """Use only the original native control as a prior. Never fit target results as labels."""
    require(not data["overrun_ns"], "profiling overrun cannot guide tuning")
    require(not data.get("prefix_deficit_ns"), "underfunded profiling prefix cannot guide tuning")
    require(data["synthetic"] or data["lease_verified"], "unsettled profiling leases")
    base, cfg = _layout(plan["preflight"]["profiles"], CONTROL)
    require(
        digest(cfg) == digest(case["baseline"])
        and all(digest(case[k]) == digest(base[k]) for k in ("hardware", "limits"))
        and all(digest(v) == digest(base["model"].get(k)) for k, v in case["model"].items())
        and base.get("chunked_prefill", True) == case.get("chunked_prefill", True),
        "different rewrite profile model, settings or hardware",
    )
    if "checkpoints" in case:
        pin = case["checkpoints"]["target"]
        spec = plan["arms"][CONTROL]
        require(
            pin["weights_sha256"] == spec["model_sha256"]
            and pin["tokenizer_bundle_sha256"] == spec["tokenizer_sha256"]
            and pin["manifest_sha256"] == digest(plan["preflight"]["manifests"]["target"]),
            "different rewrite target checkpoint",
        )
    require(
        not data["synthetic"] or case.get("synthetic") is True,
        "fixture profiling requires an explicit synthetic case",
    )
    native = data["primary"][CONTROL]
    view = native["exposure"]
    n = len(view["ranks"])
    widths = data["sections"]["batches"]
    cells = [r["arms"][CONTROL] for r in widths]
    dominant = native["dominant"]
    warnings = []
    if any(c["dominant"] != dominant for c in cells):
        warnings.append("batch_disagreement")
        dominant = "unknown"
    return dict(
        schema="switch-rewrite-prior/v2",
        dominant=dominant,
        features=_signature(native),
        **({"chain_context": chain.features(native)} if "chain" in native else {}),
        **({"allocation": native["allocation"]} if "allocation" in native else {}),
        **(
            {
                "runtime_sites": native["runtime_sites"],
                "site_coverage": native["site_coverage"],
                "site_review": sites.opportunity(data, CONTROL),
            }
            if "runtime_sites" in native
            else {}
        ),
        hotspots=native["hotspots"][:20],
        width_context=[dict(batch=w["batch"], **_context(c)) for w, c in zip(widths, cells)],
        observed_ranks=n,
        expected_ranks=n,
        source="rewrite_msprof",
        warnings=warnings,
        synthetic=data["synthetic"],
        included_phases=["prefill", "mixed", "decode"],
        evidence_sha256=data["bundle_sha256"],
        execution_fingerprints=data["execution_fingerprints"],
        plan_sha256=data["plan_sha256"],
        control_sha256=control_pin(plan),
        scope="offline",
        deployment_permitted=False,
    )


def interactions(profile, cfg, *, chunked=True):
    """Unitless, width-specific GP interactions. Never feed an arm's speedup or output."""
    if profile.get("source") != "rewrite_msprof":
        return []
    values = []
    chunk = cfg["prefill_chunk"] if chunked else 0
    with_work = ["work" in c for c in profile["width_context"]]
    if profile.get("schema") == "switch-rewrite-prior/v2" or any(with_work):
        require(with_work and all(with_work), "partial scheduler work context")
    for c in profile["width_context"]:
        fill = min(1.0, c["batch"] / cfg["dp"])
        live = math.ceil(c["batch"] / cfg["dp"])
        confidence = (1 - c["coverage_error"]) / math.sqrt(len(profile["width_context"]))
        if "work" in c:
            w = c["work"]
            require(
                type(w) is dict
                and w.keys() == {"continued_input", "mixed_decode", "uncommitted_decode"}
                and all(v is None or type(v) in (float, int) and 0 <= v <= 1 for v in w.values()),
                "invalid scheduler work context",
            )
            # One frozen native prior per width. Unknown fractions exert no directional
            # effect. Neither the optimized arm nor formal benchmark clocks enter the GP.
            mixed = w["mixed_decode"] or 0
            values.extend(
                confidence * value
                for value in (
                    (w["continued_input"] or 0) * math.log2(1 + chunk) / 12,
                    mixed * math.log2(1 + live * chunk / cfg["max_num_batched_tokens"]),
                    mixed * math.log2(1 + live / cfg["max_num_seqs"]),
                    (w["uncommitted_decode"] or 0) * math.log2(1 + cfg["mtp"]),
                )
            )
        if "chain" in c:
            h = c["chain"]
            values.extend(
                confidence * value
                for value in (
                    h["launch"] * cfg["graph"],
                    h["compile"] * cfg["graph"],
                    h["schedule"] * math.log2(1 + chunk) / 6,
                    h["schedule"] * math.log2(1 + cfg["max_num_batched_tokens"]) / 12,
                    h["queue"] * live / cfg["max_num_seqs"],
                    h["sync"] * math.log2(cfg["tp"] * cfg["pp"]),
                    h["capacity"] * math.log2(1 + cfg["kv_cache_gib"]) / 4,
                    h["capacity"] * math.log2(1 + cfg["max_num_seqs"]) / 4,
                    h["capacity"] * cfg["graph"],
                )
            )
        values.extend(
            confidence * v
            for v in (
                c["communication"] * math.log2(cfg["tp"]) * fill,
                c["communication_tail"] * math.log2(cfg["tp"] * cfg["pp"]),
                c["memory"] * live / cfg["kv_cache_gib"],
                c["prefill_compute"] * math.log2(1 + chunk) / 6,
                c["mixed"] * math.log2(1 + live * chunk / cfg["max_num_batched_tokens"]),
                c["decode_compute"] * cfg["mtp"],
            )
        )
    return values
