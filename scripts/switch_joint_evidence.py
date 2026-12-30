"""Paired, multi-length observations. Transport and activation belong to a trusted caller."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from statistics import median
import uuid

import switch_hypic
import switch_hypic_mix as mix
from switch_large_search import screening_space
import switch_memory
import switch_pair_risk as risk
import switch_rebase
import switch_rewrite_separation as separation
from switch_capture import _batch
from switch_trial import digest, require
from switch_tuning import _finite, metrics, positive, require_fixed_clock, sha

import switch_arrival_capture as arrival
import switch_arrival_tail as tail
import switch_ascend_screen as screening
import switch_joint_contract as jc
import switch_traffic as traffic

PROTOCOL = jc.PROTOCOL
memory_target = jc.memory_target


def identity(value):
    return bool(sha(value) and value != "0" * 64)


def _service(case, policy, *records):
    require(not jc.uses_auxiliary(case), "vision and speculation require offline scope")
    switch_memory.require_service_data(case, policy, *records)
    switch_memory.require_joint_bindings(case["hardware"], case["workloads"], policy)


def _bind_request(case, policy, request):
    if "hypic_replay" in case or "hypic_replay_sha256" in request:
        require(
            "hypic_replay" in case
            and request.get("hypic_replay_sha256") == digest(case["hypic_replay"])
            and request.get("policy_sha256") == digest(policy)
            and request.get("case_sha256") == digest(case)
            and policy["scope"] == "offline",
            "unbound HYPIC request",
        )
    # Legacy hand-reviewed summaries may not have a planner request. An
    # issued step always carries the complete case and policy commitment.
    if (
        "transition_sha256" in policy
        or "arrival_steps" in case
        or "chunked_prefill" in case
        or {"step", "case_sha256", "policy_sha256", "chunked_prefill"}.intersection(request)
    ):
        require(
            request.get("chunked_prefill") is case.get("chunked_prefill")
            and ("chunked_prefill" in request) == ("chunked_prefill" in case),
            "different chunked_prefill request",
        )
        require(
            request.get("policy_sha256") == digest(policy)
            and request.get("case_sha256") == digest(case),
            "service proposal for a different implementation",
        )


def adaptive_enabled(policy):
    """Keep the original policy digest when no numerical opt-in was supplied."""
    require(isinstance(policy, dict), "expected a joint policy")
    enabled = policy.get("adaptive_gp", False)
    require(type(enabled) is bool, "adaptive_gp must be a boolean")
    return enabled


def full_lookahead_enabled(policy):
    """Keep the original policy and its receipts separate from wider searches."""
    require(isinstance(policy, dict), "expected a joint policy")
    enabled = policy.get("full_lookahead", False)
    require(type(enabled) is bool, "full_lookahead must be a boolean")
    return enabled


def validate_policy(case, profile, policy):
    tail.check_mode(case, policy)
    adaptive_enabled(policy)
    full_lookahead_enabled(policy)
    if "rewrite_profile_sha256" in case or profile.get("source") == "rewrite_msprof":
        require(
            policy["scope"] == "offline"
            and profile.get("source") == "rewrite_msprof"
            and case.get("rewrite_profile_sha256") == profile.get("evidence_sha256")
            and "operator_sha256" not in policy
            and not policy.get("attribution_sha256"),
            "instrumented profile is offline diagnostic evidence only",
        )
    loads = case["workloads"]
    if jc.uses_auxiliary(case):
        require(
            policy["scope"] == "offline",
            "vision and speculation require offline scope, as does HYPIC",
        )
    if "hypic_replay" in case:
        switch_hypic.demand(case)
        require("operator_sha256" not in policy, "test the replay layout and operator separately")
    jc.validate_goals(case)
    jc.transition_keys(policy)
    if "checkpoints" in case and ("transition_sha256" in policy or policy["scope"] == "service"):
        require(
            all(
                policy.get(k) == case["checkpoints"]["target"][k]
                for k in ("tokenizer_bundle_sha256", "weights_sha256")
            ),
            "missing or different target checkpoint",
        )
    if case.get("traffic") is not None:
        traffic.distribution(case)
        tolerance = policy.get("cache_rate_tolerance", 0)
        require(
            type(tolerance) in (float, int) and 0 <= tolerance <= 1, "invalid cache rate tolerance"
        )
    require(type(policy["same_device_count"]) is bool, "device-count policy required")
    require(policy["output_mode"] in ("exact", "natural"), "unknown output length contract")
    require(
        type(policy["budget"]) is int
        and 1 <= policy["budget"] <= 64
        and type(policy["repeats"]) is int
        and 3 <= policy["repeats"] <= 10,
        "invalid joint budget or repeats",
    )
    require(
        policy["scope"] in ("offline", "service")
        and all(
            positive(policy[k]) for k in ("ttft_ratio", "tpot_ratio", "throughput_ratio", "noise")
        )
        and _finite(policy["cost"])
        and policy["cost"] >= 0,
        "bad objectives",
    )
    require(
        len(policy["references"]) == len(loads)
        and all(identity(h) for h in policy["references"])
        and len(set(policy["references"])) == len(loads)
        and identity(policy["runtime_sha256"]),
        "missing workload references",
    )
    require(
        policy["case_sha256"] == digest(case)
        and policy["profile_sha256"] == profile["evidence_sha256"],
        "different case or profile",
    )
    attr = profile.get("attribution")
    require(
        (attr is None and policy.get("attribution_sha256") is None)
        or (
            attr is not None
            and identity(attr["evidence_sha256"])
            and policy.get("attribution_sha256") == attr["evidence_sha256"]
            and attr["profile_sha256"] == profile["evidence_sha256"]
            and attr["dominant"] == profile["dominant"]
        ),
        "different critical path attribution",
    )
    if policy["scope"] == "service":
        require(profile.get("synthetic") is False, "service needs non-fixture profile")
        _service(case, policy, profile)
    require(all(w["output_tokens"] >= 2 and w["batch"] <= 128 for w in loads), "unsupported cohort")


def check_reference(rows, w, expected):
    require(
        isinstance(rows, list)
        and len(rows) == w["batch"]
        and digest(rows) == expected
        and all(
            set(r) == {"id", "prompt_sha256", "answer_sha256"}
            and type(r["id"]) in (int, str)
            and str(r["id"]).strip()
            and identity(r["answer_sha256"])
            and identity(r["prompt_sha256"])
            for r in rows
        )
        and len({r["id"] for r in rows}) == len(rows),
        "reference drift or duplicates",
    )


def check_activation(batch, sid, cfg, runtime, seen):
    require(
        identity(sid)
        and batch["sample_id"] == sid
        and sid not in seen
        and digest(batch["activation"]) == digest(cfg)
        and batch["runtime_sha256"] == runtime,
        "stale activation or sample",
    )
    seen.add(sid)
    count = cfg["tp"] * cfg["dp"] * cfg["pp"]
    hashes = batch["rank_proofs"]
    require(
        set(hashes) == {str(i) for i in range(count)}
        and all(identity(v) and v not in seen for v in hashes.values())
        and len(set(hashes.values())) == count,
        "missing or reused rank proof",
    )
    seen.update(hashes.values())


def _groups(case):
    # A traffic trace shares one activation and clock across all classes.
    if case.get("traffic") is not None:
        return [(None, case["workloads"])]
    return list(enumerate(case["workloads"]))


def _references(case, policy, index, refs):
    if index is None:
        mix = traffic.distribution(case)
        require(isinstance(refs, list) and len(refs) == len(mix), "reference set incomplete")
        for i, row in enumerate(mix):
            check_reference(refs[i], dict(batch=row["concurrency"]), policy["references"][i])
    else:
        check_reference(refs, case["workloads"][index], policy["references"][index])


def _measure(case, policy, cfg, index, requests, refs, warmup):
    if index is None:
        return arrival.measure(
            case,
            cfg,
            requests,
            refs,
            warmup=warmup,
            tolerance=policy.get("cache_rate_tolerance", 0),
        )
    return {index: metrics(dict(requests=requests), case["workloads"][index], refs)}, None


def verify(case, policy, request, receipt, seen, *, _profile_audit=None):
    """Recompute all scores. Never accept a caller's aggregate in lieu of paired samples."""
    require("reprofile_pending" not in receipt, "unsettled reprofile stream")
    require(
        "reprofile_failures_sha256" not in receipt or "screen_prefix_sha256" in request,
        "unbound reprofile failures",
    )
    name = request["candidate"]
    tail.check_mode(case, policy)
    profiling = _profile_audit is not None
    require(not profiling or "arrival_steps" in case, "arrival profile without steps")
    require(
        all("arrival_path" not in obj and "site_calls" not in obj for obj in (receipt, request)),
        "unexpected arrival path",
    )
    # Historical offline cost replays may have only a case pin. Explicit
    # prefill settings and all service receipts still need both commitments.
    if (
        policy["scope"] == "service"
        or "arrival_steps" in case
        or "chunked_prefill" in case
        or "chunked_prefill" in request
        or "hypic_replay" in case
        or "hypic_replay_sha256" in request
    ):
        _bind_request(case, policy, request)
    require(
        receipt["protocol"] == (tail.PROFILE if profiling else jc.protocol_for(case))
        and receipt["request_sha256"] == digest(request)
        and receipt["scope"] == policy["scope"]
        and receipt["candidate"] == name,
        "unscheduled treatment or contract drift",
    )
    if policy["scope"] == "service":
        _service(case, policy, request, receipt)
    if case.get("traffic") is None:
        require_fixed_clock(receipt)
    groups = _groups(case)
    # Older generic adapters could omit order pins. A priced checkpoint
    # trace always has them, even if every arm has lost the field.
    priced_trace = (
        case.get("traffic") is not None
        and {"checkpoints", "price", "rewrite_reserves_sha256"} <= case.keys()
    )
    # Only the funded Ascend host with a reviewed profile batch promises
    # per-slot cache archives. Other adapters can still supply them optionally.
    host_trace = (
        priced_trace
        and {"profile_batch_sha256", "profile_prompts_sha256", "screen_allocation_sha256"}
        <= case.keys()
    )
    observed_cache = host_trace or any(
        "screen_cache" in arm for cell in receipt["cells"] for pair in cell["pairs"] for arm in pair
    )
    if observed_cache:
        screening.cache_pair(case, request["control"], request["treatment"])
    paths = dict(control=[], treatment=[]) if mix.mixed(case) else None
    require(len(receipt["cells"]) == len(groups), "missing or extra workload")
    summaries, identity_rows, reasons = [], [], set()
    loads = case["workloads"]
    first = {}
    values = [{"control": [], "treatment": []} for _ in loads]
    wall = {"control": [], "treatment": []} if case.get("traffic") is not None else None
    tails = {}
    if wall is not None:
        jobs = tail.layout(case)
        width = case["baseline"]["concurrency"]
        rounds = {k: [] for k in tail.ARMS}
    for (index, work), cell in zip(groups, receipt["cells"]):
        require("arrival_path" not in cell and "site_calls" not in cell, "unexpected arrival path")
        ordered = (
            priced_trace
            or "arrival_steps" in case
            or any("arrival_order_sha256" in arm for pair in cell["pairs"] for arm in pair)
        )
        if index is not None:
            require_fixed_clock(cell)
        refs = cell["reference"]
        _references(case, policy, index, refs)
        require(
            cell["workload_sha256"] == digest(work) and len(cell["pairs"]) == policy["repeats"] + 1,
            "changed workload or insufficient rounds",
        )
        for j, pair in enumerate(cell["pairs"]):
            order = [name, "control"] if j % 2 else ["control", name]
            require([b["arm"] for b in pair] == order, "wrong paired order")
            for b in pair:
                require("site_calls" not in b, "gate calls require a separate arrival path")
                if index is not None:
                    require_fixed_clock(b)
                arm = "control" if b["arm"] == "control" else "treatment"
                cfg = jc.activation_settings(case, request[arm])
                check_activation(b, b["sample_id"], cfg, policy["runtime_sha256"], seen)
                counts = switch_hypic.verify_hits(case, b, cfg, index, warmup=j == 0)
                if paths is not None:
                    mix.tail_ns(b)
                    if j:
                        paths[arm].append(counts)
                else:
                    require("hypic_tail_ns" not in b, "unexpected HYPIC drain")
                if "hypic_replay" in case:
                    require(
                        b.get("hypic_observation_sha256")
                        == mix.seal(b, receipt["request_sha256"], cell["workload_sha256"], j),
                        "HYPIC events or measured stream changed",
                    )
                else:
                    require("hypic_observation_sha256" not in b, "unexpected HYPIC observation")
                identity_rows.append([b["sample_id"], b["rank_proofs"]])
                require(b["released"] is True, "missing activation rollback")
                if observed_cache:
                    require("screen_cache" in b, "missing screening cache evidence")
                    screening.verify_cache(case, index, b, refs)
                scores, aggregate = _measure(case, policy, cfg, index, b["requests"], refs, j == 0)
                parts = tail.windows(case, cfg, b, profiling=profiling)
                if ordered:
                    require(
                        index is None
                        and b.get("arrival_order_sha256")
                        == tail.order_pin(
                            b,
                            receipt["request_sha256"],
                            cell["workload_sha256"],
                            j,
                            receipt["protocol"],
                        ),
                        "unbound or reordered arrival sample",
                    )
                if profiling:
                    _profile_audit.add(b, arm, j)
                if paths is not None:
                    scores[index][0]["throughput_tps"] = mix.completed_rate(b)
                if j and wall is not None:
                    wall[arm].append(aggregate)
                    rounds[arm].append(
                        tail.collect(
                            tails, jobs, width, b["requests"], arm, parts, policy["repeats"]
                        )
                    )
                for i, (obs, signature) in scores.items():
                    if obs["quality"] != 1 or signature != first.setdefault(i, signature):
                        reasons.add("reference_or_length")
                    if any(stop != "stop" for _, stop, _ in signature):
                        reasons.add("termination")
                    if policy["output_mode"] == "exact" and any(
                        n != loads[i]["output_tokens"] for n, _, _ in signature
                    ):
                        reasons.add("short_output")
                    if j:
                        values[i][arm].append(obs)
    goals = case.get("baseline_goals")
    for i, w in enumerate(loads):
        arms = {
            arm: {k: median(r[k] for r in results) for k in jc.KEYS}
            for arm, results in values[i].items()
        }
        summary = dict(
            workload=w,
            **arms,
            **jc.score_cell(
                arms["control"], arms["treatment"], policy, goals[i] if goals else None
            ),
        )
        if wall is not None:
            summary["trace"] = {
                arm: [
                    {
                        k: r[k]
                        for k in (
                            *jc.KEYS,
                            "tokens",
                            "start_ms",
                            "end_ms",
                            "cached_tokens",
                            "cache_hit_rate",
                            "queue_p95_ms",
                        )
                    }
                    for r in results
                ]
                for arm, results in values[i].items()
            }
        summaries.append(summary)
    score = jc.summarize(summaries, policy, goals, wall)
    replay_mix = mix.summarize(paths) if paths is not None else None
    missed = replay_mix is not None and not replay_mix["matched"]
    if reasons or missed:
        score["margins"] = None
    else:
        # Output counts were checked against the same per-request signatures.
        # Exclude warmups and never add the durations of overlapping cohorts.
        rates = (
            None
            if wall is not None
            else [
                {arm: [r["throughput_tps"] for r in results] for arm, results in cell.items()}
                for cell in values
            ]
        )
        pooled, _ = risk.joint(summaries, policy, goals, fixed=rates, wall=wall)
        risk.constrain(score, pooled)
        if wall is not None:
            tail.constrain(
                score,
                summaries,
                policy,
                goals,
                [p["concurrency"] for p in case["traffic"]],
                width,
                [tails[k] for k in sorted(tails)],
                traced="arrival_steps" in case,
            )
            if not profiling:
                score["arrival_witness"] = tail.witness(score["arrival_tail"], jobs, rounds)
        if policy["scope"] == "service" and rates is not None:
            score["paired_rates"] = rates
    passed = not reasons and not missed and min(score["margins"]) >= 0
    return dict(
        candidate=name,
        **(
            {"profile_treatment_sha256": digest(jc.activation_settings(case, request["treatment"]))}
            if "chunked_prefill" in case or "hypic_replay" in case
            else {}
        ),
        scope=receipt["scope"],
        request_sha256=receipt["request_sha256"],
        # Keep the identity independent of timing edits and follow-up annotations.
        evidence=digest(identity_rows),
        content_sha256=digest([receipt["protocol"], receipt["request_sha256"], receipt["cells"]]),
        cells=summaries,
        hard_failures=sorted(reasons),
        screening_pass=passed,
        **({"replay_mix": replay_mix} if replay_mix is not None else {}),
        deployment_permitted=False,
        **score,
        **({"wall": wall} if wall is not None else {}),
    )


def _reserve_attempt(directory, policy, request, allocation):
    """Reserve once per verified attempt, retaining all earlier exclusive markers."""
    stem = f"{digest(policy)}-{request['step']}"
    path = Path(directory) / (stem + ".attempt")
    if allocation is not None:
        # rank.plan has already replayed the request preceding each failure,
        # its release, review, charge and remaining trial budget.
        retries = 0
        for failure in allocation["screen_failures"]:
            if failure["step"] != request["step"]:
                continue
            require(
                path.is_file()
                and path.read_text(encoding="ascii") == failure["request_sha256"] + "\n",
                "missing or different reviewed screen attempt",
            )
            retries += 1
            path = Path(directory) / f"{stem}.retry-{retries}.attempt"
    with path.open("x", encoding="ascii") as f:
        f.write(digest(request) + "\n")


def collect(
    case,
    policy,
    request,
    references,
    activate,
    stream,
    *,
    profile,
    history=(),
    attempt_dir=None,
    root=switch_memory.ROOT,
    before=None,
    timeout_s=30,
    max_requests=4096,
    rewrite_reserves=None,
    screen_allocation=None,
    screen_allocation_sha256=None,
    screen_diagnostic=None,
    screen_model=None,
    _forecasts=None,
    arrival_profile_root=None,
    arrival_site_source=None,
    arrival_guidance=None,
):
    """One bounded step. Callbacks are Python objects, never imported from a report.
    activate(arm, config, sample_id) yields a mutable activation record. Its owner
    must set released=True on successful restoration. stream takes workload index
    before the ordinary switch_capture stream arguments.
    """
    case, policy, request, references = deepcopy((case, policy, request, references))
    import switch_joint_rank

    audit = None
    require(arrival_site_source is None or arrival_profile_root is not None, "need arrival profile")
    if arrival_profile_root is not None:
        import switch_arrival_path
        import switch_rewrite_sites as sites

        require(
            "arrival_steps" in case and policy["scope"] == "offline", "need offline arrival steps"
        )
        site = None
        if arrival_site_source is not None:
            site = sites.freeze(sites.LABEL, switch_arrival_path.local(arrival_site_source))
        audit = switch_arrival_path.Audit(
            Path(arrival_profile_root), site=site, model_source=arrival_site_source
        )
    protocol = tail.PROFILE if audit else jc.protocol_for(case)

    blocked = set()
    planned = switch_joint_rank.plan(
        case,
        screening_space(case, rewrite_reserves),
        profile,
        policy,
        history,
        root=root,
        before=before,
        rewrite_reserves=rewrite_reserves,
        screen_allocation=screen_allocation,
        screen_allocation_sha256=screen_allocation_sha256,
        screen_diagnostic=screen_diagnostic,
        screen_model=screen_model,
        arrival_guidance=arrival_guidance,
        _blocked=blocked,
        _forecasts=_forecasts,
    )
    expected = planned["decision"]
    require(
        expected["action"] == "screen" and digest(expected["request"]) == digest(request),
        "not the scheduled joint treatment",
    )
    require(
        request["case_sha256"] == digest(case)
        and request["policy_sha256"] == digest(policy)
        and request["treatment"] != request["control"]
        and request["control"] == case["baseline"]
        and request["candidate"] == digest(request["treatment"])
        and 0 <= request["step"] < policy["budget"],
        "invalid scheduled step",
    )
    require(
        positive(timeout_s)
        and timeout_s <= 3600
        and type(max_requests) is int
        and 2 * (policy["repeats"] + 1) * traffic.request_count(case) <= max_requests,
        "joint capture request budget",
    )
    require(len(references) == len(case["workloads"]), "reference set incomplete")
    for i, _ in _groups(case):
        _references(case, policy, i, references if i is None else references[i])
        if mix.mixed(case):
            ids = mix.routes(case["workloads"][i], case["hypic_replay"]["workloads"][i])
            require(ids.keys() == {r["id"] for r in references[i]}, "unbound HYPIC route IDs")
    if case.get("traffic") is not None:
        total = traffic.request_count(case)
        require(
            traffic.fits_window(case, timeout_s)
            and all(min(request[k]["concurrency"], total) <= 128 for k in ("control", "treatment")),
            "arrival window or worker budget exceeded",
        )
    if policy["scope"] == "service" or (screen_allocation is not None and attempt_dir is not None):
        require(attempt_dir is not None, "service needs a persistent attempt directory")
        # Reserve before activation. A failed trial stays consumed, even without a receipt.
        _reserve_attempt(attempt_dir, policy, request, screen_allocation)
    name = request["candidate"]
    cells = []
    seen = switch_rebase.proof_ids(policy)
    seen.update(planned.get("verified_ids", ()))
    seen.update(blocked)
    for i, w in _groups(case):
        refs = references if i is None else references[i]
        pairs = []
        for j in range(policy["repeats"] + 1):
            order = ["control", name]
            if j % 2:
                order.reverse()
            pair = []
            for arm in order:
                cfg = request["control"] if arm == "control" else request["treatment"]
                cfg = jc.activation_settings(case, cfg)
                sid = digest(uuid.uuid4().hex)
                require(sid not in seen, "stale activation or sample")
                separation.check_screen(profile, (sid,))
                rows = None
                with activate(arm, deepcopy(cfg), sid) as proof:
                    if policy["scope"] == "service":
                        switch_memory.require_service_data(proof)
                    check_activation(proof, sid, cfg, policy["runtime_sha256"], seen)
                    separation.check_screen(profile, (sid, *proof["rank_proofs"].values()))
                    frozen = {
                        k: deepcopy(proof[k])
                        for k in ("sample_id", "rank_proofs", "activation", "runtime_sha256")
                    }
                    if i is None:
                        rows = arrival.capture(case, cfg, sid, refs, stream, timeout_s)
                    else:
                        rows = _batch(lambda *args: stream(i, *args), sid, refs, w, timeout_s)
                    if policy["scope"] == "service":
                        switch_memory.require_service_data(proof)
                    require(
                        all(proof[k] == v for k, v in frozen.items()),
                        "activation changed during capture",
                    )
                require(rows and proof.get("released") is True, "missing activation rollback")
                require("site_calls" not in proof, "gate calls require a separate arrival path")
                if policy["scope"] == "service":
                    switch_memory.require_service_data(proof)
                    require(
                        all(proof[k] == v for k, v in frozen.items()),
                        "activation changed during release",
                    )
                scores, _ = _measure(case, policy, cfg, i, rows, refs, j == 0)
                for idx, (values, signature) in scores.items():
                    require(
                        values["quality"] == 1 and all(s[1] == "stop" for s in signature),
                        "unsafe result, stop collection and retain failed attempt",
                    )
                    require(
                        policy["output_mode"] == "natural"
                        or all(s[0] == case["workloads"][idx]["output_tokens"] for s in signature),
                        "output shorter than requested",
                    )
                batch = dict(arm=arm, requests=rows, released=True, **frozen)
                if "screen_cache" in proof:
                    batch["screen_cache"] = deepcopy(proof["screen_cache"])
                tail.windows(case, cfg, batch, proof, profiling=audit is not None)
                if i is None:
                    batch["arrival_order_sha256"] = tail.order_pin(
                        batch, digest(request), digest(w), j, protocol
                    )
                    if audit:
                        audit.add(batch, "control" if arm == "control" else "treatment", j)
                if "hypic_replay" in case:
                    # Rank activation is frozen before streaming. Per-request
                    # replay events are available only after the step ran.
                    require(
                        all(proof[k] == v for k, v in frozen.items()),
                        "activation changed at release",
                    )
                    if j:
                        batch["hypic_hits"] = deepcopy(proof.get("hypic_hits"))
                        switch_hypic.verify_hits(case, batch, cfg, i, warmup=False)
                    if mix.mixed(case):
                        batch["hypic_tail_ns"] = deepcopy(proof.get("hypic_tail_ns"))
                        mix.tail_ns(batch)
                    batch["hypic_observation_sha256"] = mix.seal(
                        batch, digest(request), digest(w), j
                    )
                pair.append(batch)
            pairs.append(pair)
        cells.append(dict(workload_sha256=digest(w), pairs=pairs, reference=refs))
    receipt = dict(
        scope=policy["scope"],
        protocol=protocol,
        request_sha256=digest(request),
        candidate=name,
        cells=cells,
    )
    verify(case, policy, request, receipt, set(), _profile_audit=audit.fresh() if audit else None)
    return receipt


def proposal(case, policy, profile, request, row):
    """A proposal still needs an independent evidence check and ledger adoption."""
    validate_policy(case, profile, policy)
    _bind_request(case, policy, request)
    require(
        policy["scope"] == "service"
        and row["candidate"] == request["candidate"]
        and (
            # Replaying old receipts regenerates both fields. Only historical
            # summaries outside the step protocol may lack both.
            ("step" not in request and "scope" not in row and "request_sha256" not in row)
            or (row.get("scope") == "service" and row.get("request_sha256") == digest(request))
        ),
        "offline or mismatched results cannot enter the registry",
    )
    switch_memory.require_service_data(request, row)
    if "arrival_witness" in row:
        # A matched ordinal explains a private decision, never a service label.
        row = {k: v for k, v in row.items() if k != "arrival_witness"}
    if "step" in request and not row["hard_failures"]:
        require("pooled" in row, "missing pooled throughput check")
    if "step" in request and case.get("traffic") is None and not row["hard_failures"]:
        require("paired_rates" in row, "missing verified paired rates")
    target = memory_target(case, policy, profile, request["treatment"])
    entry = dict(
        schema="model-tuning-experiment/v1",
        status="completed",
        decision="inconclusive" if row["screening_pass"] else "rejected",
        owner="model-tuning-lab",
        objective="Paired service screen across frozen workloads",
        scope="One layout versus its frozen control under separate quality review",
        environment=target,
        protocol=dict(
            **jc.contract(case, policy, profile, request["treatment"]),
            case_sha256=digest(case),
            request_sha256=digest(request),
            profile_sha256=profile["evidence_sha256"],
            attestation_sha256=policy["attestation_sha256"],
            repetitions=policy["repeats"],
        ),
        results=row,
        artifacts=["sha256:" + row[k] for k in ("evidence", "content_sha256") if k in row],
        decision_reason="Await independent review of streams, process evidence and deployment scope.",
        next_loop="Reconstruct all arms from private receipts and check the full quality matrix.",
    )
    if "paired_rates" in row:
        from switch_target_update import rates_pin

        entry["protocol"]["paired_rates_sha256"] = rates_pin(row)
    if "pooled" in row:
        entry["protocol"]["pooled_sha256"] = digest(row["pooled"])
    if "step" in request and case.get("traffic") is not None and not row["hard_failures"]:
        require("arrival_tail" in row, "missing arrival tail check")
    if "arrival_tail" in row:
        tail.check_layout(case, row["arrival_tail"])
        entry["protocol"]["arrival_tail_sha256"] = tail.pin(row)
    return switch_memory.attach(
        entry, target, gain=row["gain"], matched=not row["hard_failures"], evidence=row["evidence"]
    )
