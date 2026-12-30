"""Offline profiling, topology search, generated operators and receipt-driven replanning."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import switch_aux_trace as aux
import switch_codegen
import switch_graph
from switch_joint_contract import activation_settings
import switch_joint_evidence as evidence
import switch_joint_rank as rank
from switch_large_search import screening_space
import switch_loop
import switch_memory
import switch_patch
import switch_profile
import switch_space
import switch_hypic_mix as mix
import switch_attribution
import switch_transition
import switch_reprofile
import switch_rebase
import switch_traffic
import switch_phase_pair
import switch_screen_prefix as prefix
import switch_reprofile_recovery as recovery
from switch_p0 import save, DEMO
from switch_query_rewrite import _load as load
from switch_trial import digest, require, script_id

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/switch_joint.json"
EXAMPLES = ROOT / "examples/switch_profile"


def defaults(case, profile, *, aux_trace=None):
    """Diagnostic only. A real contract must replace these deliberately unbound references."""
    spec = case.get("speculation", {})
    policy = dict(
        scope="offline",
        budget=4,
        repeats=3,
        same_device_count=True,
        output_mode=spec.get("output_mode", "exact"),
        ttft_ratio=1.0,
        tpot_ratio=1.0,
        throughput_ratio=1.0,
        noise=0.10,
        cost=0.0,
        references=spec.get("references", [digest(["unbound", w]) for w in case["workloads"]]),
        runtime_sha256=spec.get("runtime_sha256", digest(["unbound", case["hardware"]])),
        case_sha256=digest(case),
        profile_sha256=profile["evidence_sha256"],
        attribution_sha256=profile.get("attribution", {}).get("evidence_sha256"),
    )
    if aux_trace is not None and not spec:
        policy.update(
            runtime_sha256=aux_trace["runtime_sha256"],
            references=[digest(refs) for refs in aux_trace["references"]],
        )
    return policy


def archive_context(case):
    """Historical paired results are provenance, never treatment labels for new layouts."""
    ref = case.get("evidence", {})
    if not ref.get("source"):
        return None
    rows = switch_memory.inventory()
    event = next(
        (r for r in rows if ".agents/experiments/" + r["id"] + ".yaml" == ref["source"]), None
    )
    require(event and event["sha256"] == ref["sha256"], "changed historical evidence")
    matches = []
    for sample in event["samples"]:
        target = sample["target"]
        if (
            target["model"] == case["model"]["name"]
            and target["soc"] == case["hardware"]["soc"]
            and target["framework"] == case["model"]["framework"]
            and target["tp"] == case["baseline"]["tp"]
            and target["dtype"] == case["model"]["dtype"]
        ):
            matches.extend(
                i
                for i, w in enumerate(case["workloads"])
                if "vision" not in w
                and all(target[k] == w[k] for k in ("input_tokens", "output_tokens", "batch"))
            )
    return dict(
        source=event["id"],
        sha256=event["sha256"],
        review=event["review"],
        matched_workload_indices=sorted(set(matches)),
        training_labels_used=0,
        reason="A combined historical treatment does not identify a topology or kernel effect.",
    )


def operator(
    out, profile, model, catalog, config=None, binding=None, effort=None, *, fixture=False
):
    """Emit code only when the leading exposed signature matches the selected graph region."""
    require(profile.get("source") != "arrival_msprof", "replay the arrival site bundle first")
    if profile["dominant"] != "compute" or not profile["hotspots"]:
        return dict(action="configuration_or_diagnosis")
    hot = profile["hotspots"][0]
    shape, dtype = switch_phase_pair.signature(profile, hot)
    task = dict(
        hotspot=hot,
        owner="ascend-operator-optimization",
        source_map_required=True,
        deployment_permitted=False,
    )
    if (
        hot["label"] not in ("silu_mul", "rms_norm_gated")
        or hot["family"] != "compute"
        or not shape
        or (hot["ranks"] != profile["expected_ranks"] or hot["exclusive_fraction"] <= 0)
    ):
        return dict(task, action="review_unsupported_hotspot")
    if model is None or catalog is None:
        return dict(task, action="map_source_and_catalog")
    if isinstance(shape, dict):
        bound = switch_traffic.opportunity(profile, {})
        if not bound.get("exposed"):
            return dict(task, action="require_critical_path_and_source_map")
        require(not effort, "phase-specific catalogs require separately reviewed costs")
        catalogs = catalog if isinstance(catalog, dict) else load(catalog)
        require(set(catalogs) == set(shape), "need both prefill and decode norm catalogs")
        chosen, graphs = {}, {}
        for phase in ("prefill", "decode"):
            report = switch_graph.analyze(model, catalogs[phase], config_path=config)
            chosen[phase] = switch_phase_pair.choose(report, bound["source"], shape[phase], dtype)
            graphs[phase] = report
        if binding:
            require(
                binding["task"] == chosen["prefill"] and binding["decode_task"] == chosen["decode"],
                "binding does not name both phases",
            )
        oracles = {}
        for phase, selection in chosen.items():
            save(out / ("graph-" + phase + ".json"), graphs[phase])
            path = out / ("operator-" + phase)
            switch_codegen.generate(selection, path)
            check = switch_codegen.verify(path)
            require(
                check["rollback"] and check["intentional_corruption_rejected"],
                "CPU phase oracle failed",
            )
            oracles[phase] = check
        task.update(oracle=oracles, generation_tasks=chosen, source_map_required=False)
        if not binding:
            return dict(task, action="review_patch_binding")
        built = switch_patch.build(
            out / "operator-prefill",
            out / "delivery",
            binding=binding,
            decode_dir=out / "operator-decode",
        )
        require(
            built["activated"] and built["rollback"] and not built["npu_candidate"],
            "CPU phase check failed",
        )
        save(out / "processes.json", built.pop("probes"))
        for key in ("package", "archive"):
            built[key] = Path(built[key]).name
        return dict(task, action="cpu_patch_checked", patch=built)
    if effort:
        from switch_cost import calibrate

        costs = calibrate(catalog, effort)
        save(out / "effort.json", costs)
        catalog = costs["catalog"]
    graph = switch_graph.analyze(model, catalog, config_path=config)
    save(out / "graph.json", graph)
    if graph.get("excluded") and graph["plan"] and not graph["gaps"] and binding is None:
        # A feasible fallback is a review candidate only for the attributed site.
        bound = switch_traffic.opportunity(profile, {})
        source = bound.get("source", {})
        nodes = {node["id"]: node for node in graph["nodes"]}
        blocked = {
            key: reason
            for key, reason in graph["excluded"].items()
            if graph["matches"][key]["implementation"] == hot["label"]
            and graph["matches"][key]["source_line"] == source.get("line")
            and nodes[graph["matches"][key]["output"]]["shape"] == shape
        }
        if (
            bound.get("exposed")
            and graph["source_sha256"] == source.get("sha256")
            and graph["dtype"] == dtype
            and len({graph["matches"][key]["output"] for key in blocked}) == 1
        ):
            return dict(
                task,
                action="review_existing_cover",
                owner="ascend-performance-optimization",
                source_map_required=False,
                selection=graph["plan"],
                excluded=blocked,
            )
    matches = [
        t
        for t in graph["generation_tasks"]
        if t["kind"] == hot["label"] and t["shape"] == hot["shape"] and t["dtype"] == hot["dtype"]
    ]
    if len(matches) != 1 or len(graph["gaps"]) != 1 or graph["plan"] is None:
        return dict(task, action="review_graph_or_layout")
    chosen = matches[0]
    source = switch_traffic.opportunity(profile, {}).get("source")
    if source:
        node = next(n for n in graph["nodes"] if n["id"] == chosen["node"])
        require(
            graph["source_sha256"] == source["sha256"] and node["line"] == source["line"],
            "hotspot does not match chosen source line",
        )
    cpu_example = bool(
        profile.get("source") == "rewrite_msprof"
        and profile.get("site_review")
        and profile["synthetic"]
        and binding is None
        and chosen == switch_patch.TASK
        and graph["source_sha256"] == switch_patch.SOURCE
    )
    return generate_gate(out, graph, chosen, task, binding, fixture=fixture or cpu_example)


def generate_gate(out, graph, chosen, task, binding, *, fixture=False):
    """Render a reviewed, selected graph gap and run the existing CPU rollback oracle."""
    package = out / "operator-0"
    switch_codegen.generate(chosen, package)
    result = switch_codegen.verify(package)
    require(result["rollback"] and result["intentional_corruption_rejected"], "CPU oracle failed")
    task.update(oracle=result, selection=graph["plan"], generation_task=chosen)
    if not fixture and binding is None:
        return dict(task, action="review_patch_binding")
    if binding is not None:
        require(binding["task"] == chosen, "binding does not name this graph")
    patch = switch_patch.build(package, out / "delivery", binding=binding)
    for k in ("package", "archive"):
        patch[k] = Path(patch[k]).name
    # Keep process-specific diagnostics outside the deterministic decision.
    probes = patch.pop("probes")
    save(out / "processes.json", probes)
    if fixture:
        require(
            patch["activated"] and patch["rollback"], "fixture patch did not activate and restore"
        )
    return dict(
        task,
        action="cpu_patch_checked" if fixture else "static_delivery_review",
        patch=patch,
        source_map_required=not fixture,
    )


def contrast(profile, after):
    """Compare like-for-like scope after the caller has bound a second capture."""
    synced = "synchronization" in profile and "synchronization" in after
    aligned = True
    if synced:
        from switch_profile_feedback import aligned as same_steps, validate, phase_names

        before, later = (r["synchronization"] for r in (profile, after))
        for data, report in ((before, profile), (later, after)):
            validate(data, report["evidence_sha256"])
            require(
                sorted(phase_names(data)) == report["included_phases"], "different profile phases"
            )
        require(
            before["workload_sha256"] == later["workload_sha256"]
            and before["lease_sha256"] != later["lease_sha256"]
            and len(before["phases"]["decode"]["steps"]) == len(later["phases"]["decode"]["steps"]),
            "different profile workload or reused allocation",
        )
        aligned = same_steps(before, later)
    require(
        after["evidence_sha256"] != profile["evidence_sha256"]
        and (synced or after["included_phases"] == profile["included_phases"])
        and after["synthetic"] == profile["synthetic"]
        and (after["dominant"] != "unknown" or synced)
        and profile["dominant"] != "unknown",
        "incomparable or reused follow-up profile",
    )
    return dict(
        previous=profile["dominant"],
        current=after["dominant"],
        delta_fraction=(
            {k: v - profile["features"][k] for k, v in after["features"].items()}
            if aligned
            else None
        ),
        **({"aligned_steps": False} if not aligned else {}),
        next_step="recapture" if after["dominant"] == "unknown" else "review_profile",
        causal_gain_proven=False,
    )


def trace(folder, count, cfg):
    if (folder / "receipt.json").exists():
        record = switch_reprofile._read(folder)
        require(
            record["plan"]["treatment_sha256"] == digest(cfg)
            and record["plan"]["expected_ranks"] == count,
            "different capture treatment",
        )
        return record["profile"]
    return switch_profile.analyze(folder, expected_ranks=count)


def preview(case, policy, result, after, out, *, root=ROOT, before=None, aux_trace=None):
    """The paired after profile belongs to the last trial, never an earlier winner."""
    decision = result["decision"]
    cfg = result["requests"][-1]["treatment"]
    if (
        not switch_rebase.reviewable(result["observations"][-1])
        or "operator_sha256" in cfg
        or not decision["remaining"]
        or decision["action"] != "screen"
        or after["dominant"] == "unknown"
        or (policy.get("attribution_sha256") and "attribution" not in after)
    ):
        return None
    follow = dict(case, baseline=cfg)
    if case.get("price") is not None:
        follow["price"] = dict(
            case["price"],
            card_seconds=decision["estimated_card_seconds_left"],
            remaining_card_ns=decision["screen_budget"]["remaining_ns"],
        )
    # Do not carry service attestation, operator authorization or the old profile forward.
    advisory = dict(defaults(follow, after, aux_trace=aux_trace), budget=decision["remaining"])
    for key in (
        "references",
        "output_mode",
        "repeats",
        "same_device_count",
        "ttft_ratio",
        "tpot_ratio",
        "throughput_ratio",
        "cost",
        "noise",
        "wall_speedup_goal",
        "local_speedup_scenario",
        "cache_rate_tolerance",
        "objective",
        "gp_calibration",
        "adaptive_gp",
        "full_lookahead",
    ):
        if key in policy:
            advisory[key] = policy[key]
    switch_rebase.bind(case, policy, result, follow, advisory)
    future = rank.plan(
        follow,
        switch_space.enumerate_space(follow),
        after,
        advisory,
        root=root,
        before=before,
        aux_trace=aux_trace,
    )
    future.update(dominant=after["dominant"], profile_sha256=after["evidence_sha256"])
    save(out / "next-case.json", follow)
    save(out / "next-policy.json", advisory)
    save(out / "next-preview.json", future)
    return future


def _attributed_after(after, events, model_path):
    require(events is not None, "need comparable post-treatment events")
    data = switch_attribution.attribute(after, events, model_path=model_path)
    return dict(
        after, attribution=data, device_dominant=after["dominant"], dominant=data["dominant"]
    )


def _paired_profile(
    after, receipt, phase, *, attributed, events=None, model_path=None, plain_trace=False
):
    """Rebuild the post-treatment critical path without borrowing baseline events."""
    # Older standalone task exports have no phase comparison or host attribution.
    legacy = plain_trace and not attributed and "reprofile_phase" not in receipt
    require(
        phase in ("prefill", "decode")
        and (legacy or receipt.get("reprofile_phase") == phase)
        and receipt.get("after_profile_sha256") == after["evidence_sha256"],
        "unbound after profile or reprofile phase",
    )
    require(
        digest(receipt.get("synchronization")) == digest(after.get("synchronization")),
        "different synchronized after profile",
    )
    if not attributed:
        require(
            events is None and "after_attribution_sha256" not in receipt,
            "unexpected post-treatment events",
        )
        return after
    result = _attributed_after(after, events, model_path)
    require(
        receipt.get("after_attribution_sha256") == result["attribution"]["evidence_sha256"],
        "different post-treatment attribution",
    )
    return result


def trial(
    case,
    policy,
    profile,
    baseline_dir,
    out,
    *,
    history,
    references,
    activate,
    stream,
    profile_step,
    profile_capture,
    profile_activation,
    run_id,
    phase="decode",
    after_events=None,
    model_path=None,
    attempt_dir=None,
    max_requests=4096,
    timeout_s=30,
    root=ROOT,
    before=None,
    rewrite_reserves=None,
    screen_allocation=None,
    screen_allocation_sha256=None,
    screen_diagnostic=None,
    screen_model=None,
    settle_screen=None,
    settle_reprofile=None,
    resume_reprofile=False,
    arrival_guidance=None,
):
    """Run a single scheduled comparison using caller-owned actions, then reprofile separately.

    The caller owns authorization, deadlines and endpoint leases. All configuration
    and code paths used for acquisition must be independently checked by the owner.
    An attributed baseline requires after_events(folder) to return the event file after release.
    A pinned screen requires settle_screen(request, receipt) -> (extended_allocation, pin).
    Its separate reprofile needs a quote and settle_reprofile(request, paired_receipt).
    A screen by itself never establishes the independent quality/performance goal.
    """
    require(phase in ("prefill", "decode"), "invalid reprofile phase")
    require(not aux.required(case), "private auxiliary trace is for offline replay only")
    funded = prefix.PIN in case
    require(
        type(resume_reprofile) is bool and (not resume_reprofile or funded),
        "reprofile retry needs a funded trial",
    )
    require(
        callable(settle_screen) if funded and not resume_reprofile else settle_screen is None,
        "need settle_screen exactly when using a screen allocation",
    )
    attributed = "attribution" in profile
    require(
        (after_events is None and not attributed) or (attributed and callable(after_events)),
        "post-treatment event reader must match baseline attribution",
    )
    require(policy["same_device_count"], "paired reprofile needs the same device count")
    base = switch_reprofile._read(baseline_dir)
    require(
        base["plan"]["treatment_sha256"] == digest(activation_settings(case, case["baseline"]))
        and base["plan"]["identity_sha256"] == policy["runtime_sha256"]
        and all(profile[k] == v for k, v in base["profile"].items() if k != "dominant")
        and profile.get("device_dominant", profile["dominant"]) == base["profile"]["dominant"],
        "baseline capture drift",
    )
    space = screening_space(case, rewrite_reserves)
    replay = dict(
        _forecasts=rank.ForecastReplay(),
        arrival_guidance=arrival_guidance,
        root=root,
        before=before,
        rewrite_reserves=rewrite_reserves,
        screen_allocation=screen_allocation,
        screen_allocation_sha256=screen_allocation_sha256,
        screen_diagnostic=screen_diagnostic,
        screen_model=screen_model,
    )
    plan = rank.plan(case, space, profile, policy, history, **replay)
    if resume_reprofile:
        request = recovery.retry_request(plan, history, screen_allocation, run_id, phase)
    elif plan["decision"]["action"] != "screen":
        return plan
    else:
        request = plan["decision"]["request"]
    out = Path(out)
    out.mkdir(exist_ok=False)
    save(out / "request.json", request)
    if resume_reprofile:
        receipt = deepcopy(history[-1])
        history = history[:-1]
    else:
        receipt = evidence.collect(
            case,
            policy,
            request,
            references,
            activate,
            stream,
            profile=profile,
            history=history,
            attempt_dir=attempt_dir,
            timeout_s=timeout_s,
            max_requests=max_requests,
            **replay,
        )
    pending = funded and callable(settle_reprofile) and case["price"].get("reprofile_s", 0) > 0
    save(out / "stream.json", dict(receipt, reprofile_pending=True) if pending else receipt)
    if resume_reprofile:
        updated = plan
    else:
        if funded:
            # Preserve the raw receipt on a failed settlement. Never reprice a
            # different history or allow a retry to replace this completed step.
            closed = settle_screen(deepcopy(request), deepcopy(receipt))
            require(type(closed) in (tuple, list) and len(closed) == 2, "missing screen settlement")
            source, pin = closed
            require(
                type(source) is dict
                and type(source.get("leases")) is list
                and len(source["leases"]) == len(history) + 1
                and type(source["leases"][-1]) is dict
                and "reprofile" not in source["leases"][-1]
                and recovery.FAILURES not in source["leases"][-1]
                and digest(dict(source, leases=source["leases"][:-1])) == screen_allocation_sha256
                and digest(source) == pin,
                "screen settlement must append one closed lease to the pinned history",
            )
            replay.update(screen_allocation=source, screen_allocation_sha256=pin)
        updated = rank.plan(case, space, profile, policy, [*history, receipt], **replay)
    if funded:
        import switch_screen_reprofile as reprofile

        gate = reprofile.admission(case, request, updated, settle_reprofile)
        if gate["reason"]:
            if pending:
                save(out / "screened.json", receipt)
            save(out / "reprofile-review.json", gate)
            save(out / "decision.json", updated)
            return dict(updated, comparison=None, next_preview=None, reprofile=gate)
    elif (
        mix.missed(updated["observations"][-1])
        or updated["observations"][-1]["hard_failures"]
        or updated["decision"].get("screen_budget", {}).get("overrun_ns")
    ):
        save(out / "decision.json", updated)
        return dict(updated, comparison=None, next_preview=None)
    comparison = None
    settings = activation_settings(case, request["treatment"])
    expected = digest(settings), policy["runtime_sha256"]

    def active(proof):
        return (
            proof.get("treatment_sha256")
            == digest(activation_settings(case, request["treatment"]))
            == expected[0]
            and proof.get("identity_sha256") == policy["runtime_sha256"] == expected[1]
        )

    if funded:
        # A pending stream is never an issued continuation. A process kill
        # leaves evidence of intent even if the capture cannot write a receipt.
        require(run_id != base["plan"]["run_id"], "duplicate reprofile run")
        switch_reprofile._protocol(
            run_id, expected[1], expected[0], base["plan"]["expected_ranks"], 1, 1, 2
        )
        if resume_reprofile:
            recovery.reserve_retry(attempt_dir, request, screen_allocation)
        save(
            out / "reprofile-start.json",
            recovery.mark(request, receipt, run_id, phase, replay["screen_allocation_sha256"]),
        )
    stage = "activation"
    proof = None
    try:
        with profile_activation(deepcopy(settings)) as proof:
            require(active(proof), "wrong profile activation")
            stage = "collect"
            comparison = switch_reprofile.reprofile(
                baseline_dir,
                out / "after",
                run_id=run_id,
                identity_sha256=policy["runtime_sha256"],
                treatment_sha256=expected[0],
                step=profile_step,
                capture=profile_capture,
                target=phase,
                timeout_s=timeout_s,
            )
            stage = "release"
        require(
            proof.get("released") is True
            and active(proof)
            and comparison
            and switch_reprofile.retained(case, comparison),
            "incomplete reprofile or release, keep the stream and inspect before continuing",
        )
        stage = "compare"
        events = after_events(out / "after") if after_events is not None else None
        raw = switch_reprofile._read(out / "after")
        require(
            raw["receipt_sha256"] == comparison["after_sha256"]
            and base["receipt_sha256"] == comparison["before_sha256"],
            "capture changed during paired trial",
        )
        after = raw["profile"]
        receipt.update(after_profile_sha256=after["evidence_sha256"], reprofile_phase=phase)
        if "synchronization" in after:
            receipt["synchronization"] = deepcopy(after["synchronization"])
        if after_events is not None:
            stage = "attribution"
            after = _attributed_after(after, events, model_path)
            receipt["after_attribution_sha256"] = after["attribution"]["evidence_sha256"]
            save(out / "after.json", after)
    except BaseException as exc:
        if funded:
            path = out / "after" / "receipt.json"
            collector = load(path) if path.is_file() else None
            released = isinstance(proof, dict) and proof.get("released") is True
            if stage == "release" and released and active(proof) and collector:
                stage = "collect" if collector["status"] == "failed" else "compare"
            event = recovery.incident.build(
                request,
                recovery.raw(receipt),
                run_id,
                phase,
                stage,
                type(exc).__name__,
                released,
                collector,
            )
            save(out / "reprofile-incident.json", event)
        raise
    save(out / "paired.json", receipt)
    if funded:
        # A failed settlement leaves both receipts for independent review.
        # Never publish the stale decision computed before this activation.
        closed = settle_reprofile(deepcopy(request), deepcopy(receipt))
        source, pin = reprofile.extension(closed, replay["screen_allocation_sha256"])
        replay.update(screen_allocation=source, screen_allocation_sha256=pin)
    if funded or "synchronization" in after:
        updated = rank.plan(case, space, profile, policy, [*history, receipt], **replay)
    save(out / "decision.json", updated)
    future = preview(case, policy, updated, after, out, root=root, before=before)
    return dict(updated, comparison=comparison, next_preview=future)


def transition(args, case):
    inputs = (args.source_config, args.target_config, args.implementations)
    if not any(inputs):
        require(
            "checkpoints" not in case
            and not (args.baseline_evidence or args.integration or args.implementation_effort),
            "provide the model pair and catalog",
        )
        return None
    require(all(inputs), "incomplete source, target or catalog")
    return switch_transition.assess(
        case,
        args.source_config,
        args.target_config,
        load(args.implementations),
        load(args.baseline_evidence) if args.baseline_evidence else None,
        integration=args.integration,
        implementation_effort=args.implementation_effort,
        before=args.before,
    )


def _screen_options(args, case):
    path = getattr(args, "screen_allocation", None)
    pin = getattr(args, "screen_allocation_sha256", None)
    diagnostic = getattr(args, "screen_diagnostic", None)
    audit = getattr(args, "screen_cost_audit_bp", None)
    if prefix.PIN not in case:
        require(
            path is None and pin is None and diagnostic is None and audit is None,
            "unbound screen allocation",
        )
        return {}
    require(
        path is not None and pin is not None and "rewrite_reserves_sha256" in case,
        "supply --screen-allocation and --screen-allocation-sha256 with a reserved case",
    )
    if "rewrite_profile_sha256" in case:
        require(diagnostic is None, "selected rewrite profile conflicts with --screen-diagnostic")
        diagnostic = args.profile
    source = load(path)
    require(
        type(source) is dict
        and digest(source) == pin
        and digest(source.get("header")) == case[prefix.PIN],
        "different screen allocation or header",
    )
    return dict(
        screen_allocation=source,
        screen_allocation_sha256=pin,
        screen_diagnostic=diagnostic,
        screen_model=args.model if diagnostic is not None else None,
    )


def run(args, out):
    fixture = args.mode == "demo"
    audit_reviews = getattr(args, "review_audit", False)
    audit_decisions = getattr(args, "decision_audit", False)
    case = load(CONFIG if fixture else args.case)
    policy = load(args.policy) if args.policy else None
    adaptive = evidence.adaptive_enabled(policy) if args.policy else False
    full = evidence.full_lookahead_enabled(policy) if args.policy else False
    if getattr(args, "full_lookahead", False):
        require(
            policy is None or policy.get("full_lookahead", True) is True,
            "--full-lookahead conflicts with policy.full_lookahead",
        )
        full = True
        if policy is not None:
            policy["full_lookahead"] = True
    if getattr(args, "adaptive_gp", False):
        require(
            policy is None or policy.get("adaptive_gp", True) is True,
            "--adaptive-gp conflicts with policy.adaptive_gp",
        )
        adaptive = True
        if policy is not None:
            policy["adaptive_gp"] = True
    screen = _screen_options(args, case)
    path = getattr(args, "rewrite_reserves", None)
    reserves = None
    require(
        (path is not None) == ("rewrite_reserves_sha256" in case),
        "supply both case pin and --rewrite-reserves",
    )
    if path is not None:
        reserves = load(path)
        require(
            isinstance(reserves, dict) and digest(reserves) == case["rewrite_reserves_sha256"],
            "different rewrite reservation",
        )
    source = EXAMPLES / args.trace if fixture else args.profile
    skills, warnings = switch_loop.route(
        {"mode": "joint", "task": "model switch joint " + case["model"]["name"]}
    )
    entry = transition(args, case)
    benchmark = {}
    if entry or reserves is not None or "rewrite_profile_sha256" in case:
        import switch_query_rewrite
        import switch_rewrite_preflight

        benchmark["fixed_batch_benchmark"] = dict(
            switch_query_rewrite.inspect(),
            required=True,
            required_receipts=4,
            validation_complete=False,
            rewrite_reserves_sha256=case.get("rewrite_reserves_sha256"),
            encodings=switch_rewrite_preflight.inspect_pair(
                entry or {}, args.source_config, args.target_config, switch_query_rewrite.corpus()
            ),
        )
    path = getattr(args, "aux_trace", None)
    private = aux.read(path) if path is not None else None
    require(
        (private is not None) == aux.required(case), "missing or unbound private auxiliary trace"
    )
    aux.check_config(case, private, args.target_config)
    if args.cost_inputs:
        require(
            entry
            and entry["action"] == "profile_and_tune"
            and not entry["diagnostic_only"]
            and source,
            "cost export requires verified service inputs",
        )
    if entry:
        entry["scripts"] = {
            n: script_id(n + ".py")
            for n in (
                "switch_joint",
                "switch_arch",
                "switch_checkpoint",
                "switch_auxiliary",
                "switch_vision_layout",
                "switch_visual_tokens",
                "switch_speculation",
                "switch_aux_trace",
                "switch_query_rewrite",
                "switch_rewrite_dataset",
                "switch_rewrite_preflight",
                "switch_rewrite_tokenizer",
                "switch_rewrite_capacity",
                "switch_rewrite_search",
                "switch_rewrite_capture",
                "switch_rewrite_metrics",
                "switch_pair_risk",
                "switch_rewrite_history",
                "switch_rewrite_variance",
                "switch_rewrite_cutoff",
                "switch_rewrite_quality",
                "switch_quality_pairs",
                "switch_rewrite_execution",
                "switch_rewrite_timing",
                "switch_rewrite_feedback",
                "switch_draft_trace",
                "switch_visual_trace",
                "switch_joint_contract",
                "switch_weight_files",
                "switch_hybrid_layout",
                "switch_upstream",
                "switch_gated_norm",
                "switch_transition",
                "switch_adaptation",
                "switch_state_trace",
                "switch_state_capture",
                "switch_onboarding",
                "task_cost",
                "skill_evolution",
                "check_skill_registry",
                "switch_planner",
                "switch_cost",
                "switch_space",
                "switch_trial",
                "switch_loop",
                "validate_monkeypatch_package",
            )
        }
        if "hypic_replay" in case:
            entry["scripts"]["switch_hypic"] = script_id("switch_hypic.py")
            entry["scripts"]["switch_hypic_mix"] = script_id("switch_hypic_mix.py")
        if adaptive:
            entry["scripts"]["switch_adaptive_gp"] = script_id("switch_adaptive_gp.py")
        save(out / "transition.json", entry)
        if "integration_request" in entry:
            save(out / "integration-request.json", entry["integration_request"])
        if entry["action"] != "profile_and_tune" or not source:
            require(not audit_reviews, "review audit requires a tuning decision")
            require(not audit_decisions, "decision audit requires a tuning decision")
            require(not screen, "cannot verify screen allocation before tuning")
            audit, _ = aux.verify(case, private, policy=policy, before=args.before)
            require(
                not (args.receipt or args.after or args.proposal), "transition is not ready to tune"
            )
            report = dict(
                mode=args.mode,
                scope="transition",
                **benchmark,
                **({"auxiliary_audit": audit} if audit else {}),
                synthetic_trace=None,
                dominant=None,
                skills=skills,
                warnings=warnings,
                action=entry["action"],
                operator=dict(action="not_requested"),
                enumerated=0,
                feasible=0,
                remaining=None,
                next_request=None,
                transition=entry,
                policy_sha256=digest(policy) if args.policy else None,
                **({"adaptive_gp": True} if adaptive else {}),
                **({"full_lookahead": True} if full else {}),
                deployment_permitted=False,
                device_requested=False,
            )
            save(out / "report.json", report)
            return report
    require(source is not None, "provide a local profile or a transition")
    space = screening_space(case, reserves)
    count = space["baseline_estimate"]["devices"]
    linked = "rewrite_profile_sha256" in case
    require(
        linked == (source / "rewrite-msprof.json").is_file(),
        "supply the pinned instrumented rewrite capture",
    )
    if linked:
        import switch_rewrite_msprof

        require(
            not any(
                (
                    args.events,
                    args.after,
                    args.cost_inputs,
                    args.proposal,
                    args.binding,
                    (source / "receipt.json").exists(),
                )
            ),
            "separate rewrite profiles from service, event DAG and adoption evidence",
        )
        profile = switch_rewrite_msprof.profile(case, source, model_path=args.model)
        require(profile["observed_ranks"] == count, "different rewrite topology")
    else:
        profile = trace(source, count, activation_settings(case, case["baseline"]))
    events = switch_attribution.DEMO if fixture and args.trace == "compute" else args.events
    if events:
        data = switch_attribution.attribute(profile, events, model_path=args.model)
        profile.update(
            attribution=data, device_dominant=profile["dominant"], dominant=data["dominant"]
        )
    require(not fixture or profile["synthetic"], "demo must be a labelled fixture")
    if policy is None:
        policy = defaults(case, profile, aux_trace=private)
        if adaptive:
            policy["adaptive_gp"] = True
        if full:
            policy["full_lookahead"] = True
    if linked:
        require(
            policy.get("scope") == "offline"
            and not policy.get("operator_sha256")
            and not policy.get("approved_patch_sha256"),
            "rewrite profiles support offline diagnosis and operator review only",
        )
    if entry:
        # A request from a different cover or control must not replay even if
        # the same candidate would win the ranking.
        subject = digest([entry["admission_sha256"], entry.get("baseline_sha256")])
        require(policy.setdefault("transition_sha256", subject) == subject, "different transition")
        if "checkpoints" in entry:
            pair = entry["checkpoints"]
            state = pair["target"]["weights_sha256"]
            require(policy.setdefault("weights_sha256", state) == state, "different weights")
            bundle = pair["target"]["tokenizer_bundle_sha256"]
            require(
                policy.setdefault("tokenizer_bundle_sha256", bundle) == bundle,
                "different tokenizer",
            )
            if pair["target_references"]:
                if not args.policy:
                    policy["references"] = pair["target_references"]
                require(
                    policy["references"] == pair["target_references"], "different target references"
                )
        else:
            require(
                "tokenizer_bundle_sha256" not in policy and "weights_sha256" not in policy,
                "missing checkpoint directories",
            )
        implementation = digest(
            [entry["selected"], entry.get("integration", {}).get("binding_sha256")]
        )
        require(
            policy.setdefault("implementation_sha256", implementation) == implementation,
            "different active implementation",
        )
        if "integration" in entry:
            runtime = entry["integration"]["runtime_sha256"]
            if not args.policy:
                policy["runtime_sha256"] = runtime
            require(policy["runtime_sha256"] == runtime, "different integration runtime")
            if (source / "receipt.json").exists():
                require(
                    load(source / "receipt.json")["plan"]["identity_sha256"] == runtime,
                    "profile from a different integration",
                )
            else:
                require(policy["scope"] == "offline", "need a bound integration capture")
    else:
        require(
            "transition_sha256" not in policy
            and "implementation_sha256" not in policy
            and "tokenizer_bundle_sha256" not in policy
            and "weights_sha256" not in policy,
            "bound policy requires the reviewed transition",
        )
    require("operator_sha256" not in policy, "only a verified build can add a patch")
    require(not fixture or policy["scope"] == "offline", "demo is offline only")
    evidence.validate_policy(case, profile, policy)
    if policy["scope"] == "service":
        require(profile["dominant"] != "unknown", "unverified profile")
        require(
            (source / "receipt.json").is_file()
            and load(source / "receipt.json")["plan"]["identity_sha256"]
            == policy["runtime_sha256"],
            "service identity does not match the capture",
        )
        if entry:
            require("checkpoints" in entry, "service transition requires pinned checkpoint files")
            require(
                not entry["checkpoints"].get("layout_gaps")
                and not any(
                    entry["checkpoints"][side]["unverified_layout_tensors"]
                    for side in ("source", "target")
                ),
                "review remaining checkpoint layouts before service tuning",
            )
            require(
                not entry["diagnostic_only"]
                and entry["runtime_sha256"] == policy["runtime_sha256"],
                "profile only until baseline verified",
            )
    bound = switch_traffic.opportunity(profile, policy)
    if bound.get("cannot_reach") or (bound["known"] and not bound["exposed"]):
        op = dict(action="insufficient_operator_opportunity")
    elif not fixture and profile["dominant"] == "compute" and not bound["known"]:
        op = dict(action="require_critical_path_and_source_map")
    else:
        if not fixture and args.model and profile["dominant"] == "compute":
            require(
                bound["source"]["sha256"]
                == hashlib.sha256(args.model.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                "different hot path source",
            )
            if profile["hotspots"][0]["label"] == "rms_norm_gated":
                require(
                    args.config
                    and hashlib.sha256(args.config.read_bytes()).hexdigest()
                    == case["model"]["config_sha256"],
                    "need the target GDN configuration",
                )
        op = operator(
            out,
            profile,
            DEMO / "modeling.py" if fixture else args.model,
            DEMO / "catalog.json" if fixture else args.catalog,
            args.config,
            load(args.binding) if args.binding else None,
            args.effort,
            fixture=fixture,
        )
    if fixture and op.get("patch"):
        policy["operator_sha256"] = op["patch"]["archive_sha256"]
    if not fixture and op.get("patch") and policy.get("approved_patch_sha256"):
        # Runtime-specific identity must be independently reviewed before a canary.
        patch = op["patch"]
        require(
            patch["npu_candidate"]
            and policy["approved_patch_sha256"] == patch["archive_sha256"]
            and all(v["static_identity_valid"] for v in patch["validators"].values()),
            "unverified patch admission",
        )
        policy["operator_sha256"] = patch["archive_sha256"]
    receipts = [load(p) for p in args.receipt]
    cost_audit = {}
    review_audit = {} if audit_reviews else None
    decision_audit = {} if audit_decisions else None
    result = rank.plan(
        case,
        space,
        profile,
        policy,
        receipts,
        before=args.before,
        calibration_audit=args.calibration_audit,
        screen_cost_audit_bp=getattr(args, "screen_cost_audit_bp", None),
        _cost_audit=cost_audit,
        _review_audit=review_audit,
        _decision_audit=decision_audit,
        aux_trace=private,
        rewrite_reserves=reserves,
        **screen,
    )
    require(
        result["decision"]["action"] != "reprofile_review"
        or not (args.proposal or args.cost_inputs or args.after),
        "review failed reprofile before export or pairing",
    )
    if args.cost_inputs:
        from switch_joint_accounting import export_inputs

        export_inputs(out / "task-cost", entry, policy, result, receipts)
    comparison = None
    if args.after:
        require(
            receipts
            and not result["observations"][-1]["hard_failures"]
            and not mix.missed(result["observations"][-1]),
            "need a valid paired screen",
        )
        cfg = result["requests"][-1]["treatment"]
        after = trace(args.after, cfg["tp"] * cfg["dp"] * cfg["pp"], activation_settings(case, cfg))
        after = _paired_profile(
            after,
            receipts[-1],
            args.phase,
            attributed="attribution" in profile,
            events=args.after_events,
            model_path=args.model,
            plain_trace=not (source / "receipt.json").exists()
            and not (args.after / "receipt.json").exists(),
        )
        comparison = contrast(profile, after)
        if (source / "receipt.json").exists():
            comparison["phase_compare"] = switch_reprofile.pair(
                source, args.after, target=args.phase
            )
            require(
                switch_reprofile.retained(case, comparison["phase_compare"]),
                "incomplete paired profile",
            )
        future = preview(case, policy, result, after, out, before=args.before, aux_trace=private)
        if future:
            comparison["new_control"] = digest(cfg)
            comparison["next_step"] = "rebaseline_and_replan"
        save(out / "after.json", after)
    if args.proposal:
        require(receipts, "need verified receipt")
        proposal = evidence.proposal(
            case, policy, profile, result["requests"][-1], result["observations"][-1]
        )
        save(out / "proposal.json", proposal)
    shards = None
    if fixture:
        from switch_shards import check

        shards = check(space)
    for name, value in (
        ("case", case),
        ("profile", profile),
        ("policy", policy),
        ("space", space),
        ("decision", result),
    ):
        save(out / (name + ".json"), value)
    code = {
        n: script_id(n + ".py")
        for n in (
            "switch_joint",
            "switch_joint_rank",
            "switch_target_update",
            "switch_screen_budget",
            "switch_screen_usage",
            "switch_screen_prefix",
            "switch_screen_reprofile",
            "switch_reprofile_recovery",
            "switch_reprofile_incident",
            "switch_screen_risk",
            "switch_task_timeline",
            "switch_query_rewrite",
            "switch_rewrite_dataset",
            "switch_rewrite_preflight",
            "switch_rewrite_tokenizer",
            "switch_rewrite_capacity",
            "switch_rewrite_search",
            "switch_rewrite_capture",
            "switch_rewrite_metrics",
            "switch_pair_risk",
            "switch_rewrite_history",
            "switch_rewrite_variance",
            "switch_rewrite_cutoff",
            "switch_rewrite_quality",
            "switch_quality_pairs",
            "switch_rewrite_execution",
            "switch_rewrite_timing",
            "switch_rewrite_feedback",
            "switch_rewrite_budget",
            "switch_rewrite_cost",
            "switch_rewrite_usage",
            "switch_rewrite_abort",
            "switch_rewrite_probe",
            "switch_rewrite_probe_usage",
            "switch_rewrite_profile_series",
            "switch_rewrite_separation",
            "switch_rewrite_task",
            "switch_screen_leases",
            "switch_rewrite_msprof",
            "switch_rewrite_clock",
            "switch_rewrite_export",
            "switch_rewrite_exposure",
            "switch_rewrite_diagnosis",
            "switch_chain_bounds",
            "switch_rewrite_chain",
            "switch_rewrite_host",
            "switch_rewrite_host_capture",
            "switch_rewrite_allocation",
            "switch_rewrite_sites",
            "switch_rewrite_site_capture",
            "switch_rebase",
            "switch_calibration",
            "switch_checkpoint",
            "switch_auxiliary",
            "switch_vision_layout",
            "switch_visual_tokens",
            "switch_speculation",
            "switch_aux_trace",
            "switch_draft_trace",
            "switch_visual_trace",
            "switch_weight_files",
            "switch_hybrid_layout",
            "switch_upstream",
            "switch_gated_norm",
            "switch_norm_runtime",
            "switch_phase_pair",
            "switch_joint_evidence",
            "switch_arrival_capture",
            "switch_arrival_tail",
            "switch_arrival_steps",
            "switch_joint_contract",
            "switch_shards",
            "switch_profile",
            "switch_space",
            "switch_patch",
            "switch_planner",
            "switch_memory",
            "switch_capture",
            "switch_tuning",
            "switch_graph",
            "switch_codegen",
            "switch_cost",
            "switch_trial",
            "switch_loop",
            "validate_monkeypatch_package",
            "switch_attribution",
            "switch_traffic",
            "switch_reprofile",
            "switch_transition",
            "switch_adaptation",
            "switch_state_trace",
            "switch_state_capture",
            "switch_onboarding",
            "task_cost",
            "skill_evolution",
            "check_skill_registry",
            "switch_joint_transfer",
            "switch_joint_accounting",
            "switch_arch",
        )
    }
    if "hypic_replay" in case:
        code["switch_hypic"] = script_id("switch_hypic.py")
        code["switch_hypic_mix"] = script_id("switch_hypic_mix.py")
    if adaptive:
        code["switch_adaptive_gp"] = script_id("switch_adaptive_gp.py")
    if review_audit is not None:
        code["switch_rewrite_shadow"] = script_id("switch_rewrite_shadow.py")
        save(out / "review-audit.json", review_audit)
    if decision_audit is not None:
        code["switch_decision_audit"] = script_id("switch_decision_audit.py")
        save(out / "decision-audit.json", decision_audit)
    decision = result["decision"]
    if "request" in decision:
        req = decision["request"]
        differences = {
            k: dict(previous=req["control"].get(k), value=v)
            for k, v in req["treatment"].items()
            if v != req["control"].get(k)
            and (k != "prefill_chunk" or case.get("chunked_prefill", True))
        }
        save(
            out / "change.json",
            dict(
                settings=differences,
                delivery="monkeypatch" if "operator_sha256" in differences else "configuration",
                rollback=activation_settings(case, req["control"]),
                **(
                    {"activation": activation_settings(case, req["treatment"])}
                    if "chunked_prefill" in case or "hypic_replay" in case
                    else {}
                ),
                request_sha256=digest(req),
                deployment_permitted=False,
            ),
        )
    report = dict(
        schema="joint-review/v1",
        **benchmark,
        mode=args.mode,
        scope=policy["scope"],
        history_before=args.before,
        synthetic_trace=profile["synthetic"],
        dominant=profile["dominant"],
        scripts=code,
        evidence_sha256=profile["evidence_sha256"],
        skills=skills,
        warnings=warnings,
        history=archive_context(case),
        transition=entry,
        opportunity=bound,
        operator=op,
        shards=shards,
        enumerated=space["evaluated"],
        **({"hypic_replay": space["hypic_replay"]} if "hypic_replay" in space else {}),
        feasible=len(space["candidates"]),
        rejected=space["rejected"],
        after=comparison,
        action=decision["action"],
        best_screened=result["best_screened"],
        best_review_candidate=result["best_review_candidate"],
        next_request=decision.get("request"),
        **{
            k: decision[k]
            for k in (
                "screen_budget",
                "adaptive_gp",
                "full_lookahead",
                "lookahead_graph",
                "arrival_followup",
                "conditional_on_step",
                "screen_cost_risk",
                "rewrite_validation",
                "review_axes",
                "reason",
            )
            if k in decision
        },
        **({"auxiliary_audit": result["auxiliary_audit"]} if "auxiliary_audit" in result else {}),
        remaining=decision["remaining"],
        **({"gp_calibration": result["gp_calibration"]} if "gp_calibration" in result else {}),
        **({"screen_cost_audit": cost_audit} if cost_audit else {}),
        **({"review_audit_sha256": digest(review_audit)} if audit_reviews else {}),
        **(
            {
                "decision_audit_sha256": digest(decision_audit),
                "decision_stability": decision_audit["status"],
            }
            if audit_decisions
            else {}
        ),
        device_requested=False,
        deployment_permitted=False,
    )
    save(out / "report.json", report)
    return report


def manifest(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink(), "unexpected link")
        if path.is_file() and path != folder / "checksums.json":
            files[path.relative_to(folder).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return files


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["arrival-path"]:
        from switch_arrival_path import main as arrival_main

        return arrival_main(argv[1:])
    if argv[:1] == ["recover-reprofile"]:
        return recovery.main(argv[1:])
    if argv[:1] == ["replay-budget"]:
        from switch_replay_history import main as replay_main

        return replay_main(argv[1:])
    if argv[:1] == ["rewrite"]:
        if argv[1:2] == ["concurrent"]:
            from switch_rewrite_concurrent import main as concurrent_main

            return concurrent_main(argv[2:])
        if argv[1:2] == ["review-impact"]:
            from switch_rewrite_impact import main as impact_main

            return impact_main(argv[2:])
        if argv[1:2] in (["quality-freeze"], ["quality-replay"]):
            from switch_rewrite_quality import main as quality_main

            return quality_main(argv[1:])
        if argv[1:2] in (["profile-plan"], ["profile"], ["profile-usage"], ["profile-balance"]):
            from switch_rewrite_msprof import main as profile_main

            return profile_main(argv[1:])
        if argv[1:2] in (["budget"], ["reserves"]):
            from switch_rewrite_budget import main as budget_main

            return budget_main(argv[1:])
        from switch_query_rewrite import main as rewrite_main

        return rewrite_main(argv[1:])
    cli = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Run joint rewrite inspect to check the pinned query_rewrite.jsonl workload "
            "(357 rows at fixed Batch 1, 5, 8, 16). See joint rewrite report --help for "
            "paired acceptance, joint recover-reprofile --help for failed captures and "
            "joint replay-budget --help for HYPIC scheduling. Use joint arrival-path --help "
            "to replay host and device dependencies for a late request."
        ),
    )
    subs = cli.add_subparsers(dest="mode", required=True)
    for mode in ("demo", "plan"):
        s = subs.add_parser(mode)
        if mode == "plan":
            s.add_argument("case", type=Path)
            s.add_argument("profile", type=Path, nargs="?")
            s.add_argument(
                "--cost-inputs",
                action="store_true",
                help="export private verified inputs for task_cost",
            )
            for k in (
                "model",
                "catalog",
                "config",
                "binding",
                "effort",
                "source-config",
                "target-config",
                "implementations",
                "implementation-effort",
                "baseline-evidence",
                "integration",
                "events",
                "aux-trace",
                "rewrite-reserves",
                "screen-allocation",
                "screen-diagnostic",
            ):
                s.add_argument("--" + k, type=Path)
            s.add_argument("--screen-allocation-sha256")
            s.add_argument(
                "--review-audit",
                action="store_true",
                help="Compare dated fixed-batch deferrals on the same verified screening prefixes",
            )
            s.add_argument(
                "--screen-cost-audit-bp",
                type=int,
                help="Compare fixed and empirical reserves on the same closed screens, in basis points",
            )
        else:
            s.add_argument("--trace", choices=("compute", "communication"), default="compute")
            s.set_defaults(
                model=None,
                catalog=None,
                config=None,
                binding=None,
                effort=None,
                events=None,
                source_config=None,
                target_config=None,
                implementations=None,
                implementation_effort=None,
                cost_inputs=False,
                baseline_evidence=None,
                integration=None,
            )
        s.add_argument("--policy", type=Path)
        s.add_argument(
            "--full-lookahead",
            action="store_true",
            help="score every legal ordered pair in the feasible candidate pool before ranking",
        )
        s.add_argument(
            "--decision-audit",
            action="store_true",
            help="audit the final ranking and fixed-batch fee limits without issuing a new trial",
        )
        s.add_argument(
            "--adaptive-gp",
            action="store_true",
            help="opt in to adaptive integration for joint GP probabilities and lookahead",
        )
        s.add_argument(
            "--calibration-audit",
            action="store_true",
            help="score prior GP forecasts on verified receipts without changing the frozen ranking policy",
        )
        s.add_argument("--before")
        s.add_argument("--receipt", type=Path, action="append", default=[])
        s.add_argument("--after", type=Path)
        s.add_argument("--after-events", type=Path)
        s.add_argument("--phase", choices=("prefill", "decode"), default="decode")
        s.add_argument("--proposal", action="store_true")
        s.add_argument(
            "--register", help="explicit new experiment ID for a verified external proposal"
        )
        g = s.add_mutually_exclusive_group(required=True)
        g.add_argument("--out", type=Path)
        g.add_argument("--replay", type=Path)
    args = cli.parse_args(argv)
    if args.register:
        require(args.out and args.proposal and args.mode == "plan", "only new external proposals")
    if args.replay:
        old = manifest(args.replay)
        require(load(args.replay / "checksums.json") == old, "changed saved evidence")
        with tempfile.TemporaryDirectory() as tmp:
            report = run(args, Path(tmp))
            fresh = manifest(Path(tmp))
            # The three CPU probes run in fresh processes. PIDs must not be replayed as facts.
            for files in (old, fresh):
                files.pop("processes.json", None)
            changed = [k for k in sorted(set(old) | set(fresh)) if old.get(k) != fresh.get(k)]
            require(
                not changed, "input, history, code, package or decision drift: " + str(changed[:6])
            )
    else:
        args.out.mkdir(exist_ok=False)
        report = run(args, args.out.resolve())
        save(args.out / "checksums.json", manifest(args.out))
        if args.register:
            from switch_record import write_new

            write_new(
                load(args.out / "proposal.json"), args.register, ROOT / ".agents" / "experiments"
            )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "scope",
                    "dominant",
                    "synthetic_trace",
                    "enumerated",
                    "feasible",
                    "action",
                    "remaining",
                    "next_request",
                    "deployment_permitted",
                )
            }
            | dict(operator=report["operator"]["action"], replayed=bool(args.replay))
            | ({"adaptive_gp": True} if report.get("adaptive_gp") else {})
            | ({"full_lookahead": True} if report.get("full_lookahead") else {})
            | (
                {"lookahead_graph": report["lookahead_graph"]}
                if "lookahead_graph" in report
                else {}
            )
            | (
                {"decision_stability": report["decision_stability"]}
                if "decision_stability" in report
                else {}
            )
            | (
                {"auxiliary_audit": report["auxiliary_audit"]}
                if "auxiliary_audit" in report
                else {}
            )
            | (
                {
                    "calibration_status": report["gp_calibration"]["status"],
                    "calibration_evaluated": report["gp_calibration"]["evaluated"],
                }
                if "gp_calibration" in report
                else {}
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
