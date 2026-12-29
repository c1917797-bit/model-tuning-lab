"""Opt-in ranking priors from different, structurally compatible service models."""

from __future__ import annotations

from collections import Counter
from datetime import date
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import combinations_with_replacement
import math
import re
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import switch_joint_contract as jc
import switch_joint_evidence as evidence
import switch_memory as memory
from switch_joint_contract import protocol_for, target_for, traffic_contract
from switch_planner import transfer
from switch_trial import digest, require


def _same_mix(p, case):
    """Only a change of weight units, with identical ordered fixed workloads."""
    if (
        p["name"] != jc.PROTOCOL
        or p.get("traffic") is not None
        or case.get("traffic") is not None
        or "baseline_goals" in p
        or "baseline_goals" in case
        or len(p["workloads"]) != len(case["workloads"])
    ):
        return False
    ratio = None
    for src, dst in zip(p["workloads"], case["workloads"]):
        if not (evidence.positive(src["weight"]) and evidence.positive(dst["weight"])):
            return False
        scale = Fraction(str(src["weight"])) / Fraction(str(dst["weight"]))
        if (ratio is not None and ratio != scale) or dict(src, weight=dst["weight"]) != dst:
            return False
        ratio = scale
    return True


def _features(case, policy, profile, cfg, record):
    p, env = record["protocol"], record["environment"]
    model = case["model"]
    fields = {
        "hardware",
        "weight_index_sha256",
        "config_sha256",
        "references",
        "runtime_sha256",
        "output_mode",
        "scope",
        "dominant",
        "attestation_sha256",
    }
    if not fields <= p.keys() or p["scope"] != "service":
        return None
    # Legacy MTP records have no reviewed layer-reuse contract. The same
    # draft width on different physical depths is not the same intervention.
    steps = (case["baseline"].get("mtp"), cfg.get("mtp"))
    if not all(type(value) is int and value >= 0 for value in steps):
        return None
    if any(steps):
        depth = model["structure"].get("mtp_layers")
        if (
            type(depth) is not int
            or depth != env["structure"].get("mtp_layers")
            or max(steps) > depth
        ):
            return None
    if (
        env["model"].casefold() == model["name"].casefold()
        # Two revisions can share a byte-identical weight_map. Compare actual
        # states when both sides were verified, isolate legacy index-only rows.
        or ("weights_sha256" in p) != ("weights_sha256" in policy)
        or (
            p.get("weights_sha256", p["weight_index_sha256"])
            == policy.get("weights_sha256", model["weight_index_sha256"])
        )
        or p.get("implementation_sha256") != policy.get("implementation_sha256")
        or p.get("tokenizer_bundle_sha256") != policy.get("tokenizer_bundle_sha256")
        or digest(p["hardware"]) != digest(case["hardware"])
        or p["hardware"]["soc"] != env["soc"]
        or digest(p.get("traffic")) != digest(traffic_contract(case, policy))
        or digest(p.get("baseline_goals")) != digest(case.get("baseline_goals"))
        or digest(p["control"]) != digest(case["baseline"])
        or digest(p["treatment"]) != digest(cfg)
        or p["output_mode"] != policy["output_mode"]
        or p["dominant"] != profile["dominant"]
        or any(
            p["limits"][k] != policy[k] for k in ("ttft_ratio", "tpot_ratio", "throughput_ratio")
        )
    ):
        return None
    loads = p["workloads"]
    refs = p["references"]
    if (
        len(loads) != len(case["workloads"])
        or not isinstance(refs, list)
        or len(refs) != len(loads)
        or not all(map(evidence.identity, refs))
        or len(set(refs)) != len(refs)
        or not all(
            evidence.identity(p[k])
            for k in (
                "config_sha256",
                "weight_index_sha256",
                "runtime_sha256",
                "attestation_sha256",
            )
        )
    ):
        return None
    old_model = dict(
        name=env["model"],
        architecture=env["architecture"],
        dtype=env["dtype"],
        framework=env["framework"],
        structure=env["structure"],
        config_sha256=p["config_sha256"],
        weight_index_sha256=p["weight_index_sha256"],
    )
    if digest(env) != digest(target_for(old_model, p)):
        return None
    target = evidence.memory_target(case, policy, profile, cfg)
    if env["workload"] == target["workload"]:
        return None  # The exact prior already owns this evidence.
    # Relax only the joint signature after checking all categorical dimensions above.
    vector = memory._distance(target, {"target": dict(env, workload=target["workload"])})
    if vector is None:
        return None
    same_mix = _same_mix(p, case)
    for src, dst in zip(loads, case["workloads"]):
        for key in ("input_tokens", "output_tokens", "batch", "weight"):
            if not evidence.positive(src[key]) or not evidence.positive(dst[key]):
                return None
            ratio = 1 if same_mix and key == "weight" else src[key] / dst[key]
            if not 0.5 <= ratio <= 2:
                return None
            vector.append(math.log2(ratio) / math.sqrt(len(loads)))
    return vector


def _history(root, before, *, archive_at=None):
    """Keep accepted and rejected labels. Do not count a relabelled receipt twice."""
    root = Path(root).resolve()
    history, seen = [], set()
    for row in memory.inventory(root, _archive_at=archive_at):
        if (
            row["review"] != "adopted"
            or row["category"] not in ("paired", "negative")
            or len(row["samples"]) != 1
            or (archive_at is None and before and not memory.known_before(row, before))
        ):
            continue
        sample = row["samples"][0]
        if not sample["target"]["workload"].startswith("joint-service-"):
            continue
        path = root / ".agents/experiments" / (row["id"] + ".yaml")
        require(not path.is_symlink() and path.resolve().is_relative_to(root), "nonlocal record")
        text = path.read_text(encoding="utf-8")
        require(hashlib.sha256(text.encode()).hexdigest() == row["sha256"], "changed record")
        record = memory.lessons.mapping(text, path.name)
        p = record["protocol"]
        # inventory authenticated both pins against the same immutable record.
        keys = memory._identities(sample)
        require(all(map(evidence.identity, keys)) and seen.isdisjoint(keys), "duplicate evidence")
        seen.update(keys)
        require(
            p["name"] in (jc.PROTOCOL, jc.ARRIVALS)
            and p["scope"] == "service"
            and all(
                evidence.identity(p.get(k + "_sha256"))
                for k in ("case", "profile", "attestation", "config", "weight_index", "request")
            )
            and evidence.identity(p.get("runtime_sha256"))
            and type(p.get("repetitions")) is int
            and 3 <= p["repetitions"] <= 10
            and p["control"] != p["treatment"],
            "incomplete joint experiment identity",
        )
        history.append(dict(**row, record=record, sample=sample))
    return sorted(history, key=lambda r: (r["date"], r["id"]))


_STACK = {
    "image",
    "libraries",
    "framework_source",
    "device_binding",
    "service_settings",
    "cache_policy",
}


def _review(bundle, runtime, config, weights, tokenizer, before):
    """Check the internal consistency of an externally reviewed runtime declaration."""
    row = bundle.get(runtime)
    if not isinstance(row, dict) or set(row) != {"entry", "review"}:
        return None
    entry, review = row["entry"], row["review"]
    if not isinstance(entry, dict) or not isinstance(review, dict):
        return None
    subject = dict(
        runtime_sha256=runtime,
        config_sha256=config,
        weights_sha256=weights,
        tokenizer_bundle_sha256=tokenizer,
    )
    stack = entry.get("stack")
    if (
        set(entry) != {*subject, "author", "stack"}
        or not all(evidence.identity(v) and entry[k] == v for k, v in subject.items())
        or not isinstance(stack, dict)
        or set(stack) != _STACK
        or not all(map(evidence.identity, stack.values()))
        or len(set(stack.values())) != len(_STACK)
        or set(review) != {"state", "sha256", "reviewer", "reviewed_on", "review_by"}
        or review.get("state") != "adopted"
        or not all(
            isinstance(user, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", user)
            for user in (entry["author"], review.get("reviewer"))
        )
        or review["reviewer"] == entry["author"]
        or review.get("sha256") != digest(entry)
    ):
        return None
    try:
        reviewed = date.fromisoformat(review["reviewed_on"])
        expiry = date.fromisoformat(review["review_by"])
    except (TypeError, ValueError, KeyError):
        return None
    today = memory.date.today()
    cutoff = date.fromisoformat(before) if before else None
    # Reviews must be known before the query day and valid through that day,
    # including a future planning date. Never assume a future review has happened.
    if reviewed > today or (cutoff and reviewed >= cutoff) or expiry < (cutoff or today):
        return None
    return stack


def _runtime_proof(case, policy, protocol, before):
    old, new = protocol["runtime_sha256"], policy["runtime_sha256"]
    if old == new:
        return old
    # A full runtime digest may include checkpoint bytes. For different digests
    # compare reviewed model-independent components, never a self-asserted hash.
    bundle = policy.get("runtime_reviews")
    if not isinstance(bundle, dict):
        return None
    a = _review(
        bundle,
        old,
        protocol["config_sha256"],
        protocol.get("weights_sha256"),
        protocol.get("tokenizer_bundle_sha256"),
        before,
    )
    b = _review(
        bundle,
        new,
        case["model"]["config_sha256"],
        policy.get("weights_sha256"),
        policy.get("tokenizer_bundle_sha256"),
        before,
    )
    return digest([bundle[old], bundle[new]]) if a and a == b else None


def _target_veto(source, target, p, case, policy):
    """Preserve failures across a new review of the unchanged implementation.

    Never use a relaxed identity to borrow a positive gain. A newly supplied
    layer order also cannot erase a rejection from a legacy, untyped PP run.
    """
    normalized = dict(p)
    if _same_mix(p, case):
        normalized["workloads"] = case["workloads"]
    if "weights_sha256" in p and "weights_sha256" in policy:
        normalized["transition_sha256"] = policy["transition_sha256"]
    model = dict(source, name=source["model"])
    if "pipeline" not in p and "layer_types" in case["model"]:
        # Only add a missing order to a veto when the *same* config was
        # used. Keep the original hardware, settings, weights and references.
        if (
            p["config_sha256"] == case["model"]["config_sha256"]
            and source["structure"] == case["model"]["structure"]
            and digest(p["control"]) == digest(case["baseline"])
        ):
            layout = jc.contract(case, policy, {"dominant": p["dominant"]}, p["treatment"])
            if "pipeline" in layout:
                normalized["pipeline"] = layout["pipeline"]
    return memory._same_joint_target(target_for(model, normalized), target)


def _groups(history, case, policy, profile, candidates, before):
    """One compatibility and failure gate for live ranking and chronological replay."""
    groups = {}
    for cfg in candidates:
        key = digest(cfg)
        require(key not in groups, "duplicate transfer candidate")
        groups[key] = dict(
            cfg=cfg,
            rows=[],
            blocked_by=[],
            unverified=[],
            exact_ids=[],
            target_vetoes=[],
            pipeline_exclusions={},
        )
    # Current service protocols cannot attest visual execution or the reviewed
    # speculative capability. Do not import either positive or negative labels.
    if jc.uses_auxiliary(case):
        return groups
    for row in history:
        if before and max(row["available"], row["date"]) >= before:
            continue
        record, sample = row["record"], row["sample"]
        p = record["protocol"]
        if jc.uses_auxiliary(p) or p["name"] != protocol_for(case):
            continue
        group = groups.get(digest(p["treatment"]))
        if group is None:
            continue
        blocked = memory._unsafe(row, sample, policy["cost"])
        target = evidence.memory_target(case, policy, profile, group["cfg"])
        if sample["target"] == target:
            # prepare() gives exact memory precedence, even if its own gain
            # estimate abstains. A retest is not another cross-model opportunity.
            group["exact_ids"].append(row["id"])
            if blocked:
                group["blocked_by"].append(row["id"])
            continue
        if blocked and _target_veto(sample["target"], target, p, case, policy):
            group["blocked_by"].append(row["id"])
            group["target_vetoes"].append(row)
            continue
        vector = _features(case, policy, profile, group["cfg"], record)
        if vector is None:
            continue
        pipeline = jc.pipeline_compatibility(case, group["cfg"], p)
        if pipeline != "compatible":
            group["pipeline_exclusions"][row["id"]] = pipeline
            # Missing layout metadata cannot lift an otherwise applicable veto.
            if blocked and pipeline == "pipeline_unknown":
                group["blocked_by"].append(row["id"])
            continue
        # A missing runtime review must not silently erase a previously applicable veto.
        if blocked:
            group["blocked_by"].append(row["id"])
        proof = _runtime_proof(case, policy, p, before)
        if not proof:
            group["unverified"].append(row["id"])
            continue
        group["rows"].append((row, vector, blocked, proof))
    return groups


@lru_cache(maxsize=8)
def _patterns(n):
    """All unordered n-out-of-n resamples with their ordered multiplicities."""
    require(3 <= n <= 10, "invalid paired repeat count")
    draws = list(combinations_with_replacement(range(n), n))
    ways = [
        math.factorial(n) // math.prod(math.factorial(k) for k in Counter(row).values())
        for row in draws
    ]
    return np.asarray(draws, dtype=np.intp), np.asarray(ways, dtype=float)


def _paired_sd(control, treatment):
    """Exact empirical bootstrap of the joint-arrivals ratio of arm medians."""
    require(len(control) == len(treatment), "unpaired wall samples")
    indices, weights = _patterns(len(control))
    a = np.median(np.asarray(control, float)[indices], axis=1)
    b = np.median(np.asarray(treatment, float)[indices], axis=1)
    gains = b / a - 1
    if np.all(gains == gains[0]):
        return 0.0
    center = np.average(gains, weights=weights)
    return float(np.sqrt(np.average((gains - center) ** 2, weights=weights)))


def _observations(rows, noise):
    """Whiten context errors while capping the precision contributed by each checkpoint."""
    clusters = {}
    counts = Counter()
    for row, vector, _, _ in rows:
        p = row["record"]["protocol"]
        # A renamed checkpoint or a new answer set is not another model.
        # Different task features may inform slopes, but share one precision budget.
        state = p.get("weights_sha256", p["weight_index_sha256"])
        key = (state, tuple(vector))
        if key not in clusters:
            clusters[key] = {}
            counts[state] += 1
        context = digest([p["config_sha256"], p["runtime_sha256"], p["references"]])
        clusters[key].setdefault(context, []).append(row)

    observations, details = [], []
    for (state, vector), contexts in clusters.items():
        means, deviations = [], []
        for batch in contexts.values():
            gains = [r["sample"]["gain"] for r in batch]
            means.append(mean(gains))
            if len(gains) > 1:
                deviations.append(stdev(gains))
        if len(means) > 1:
            deviations.append(stdev(means))
        between = max(deviations, default=None)
        members = [r for batch in contexts.values() for r in batch]
        spreads = []
        for row in members:
            if row["record"]["protocol"]["name"] == jc.ARRIVALS:
                wall = row["record"]["results"]["wall"]
                spreads.append(
                    _paired_sd(
                        [r["throughput_tps"] for r in wall["control"]],
                        [r["throughput_tps"] for r in wall["treatment"]],
                    )
                )
        # Keep one unit of source support. Don't reduce declared noise or assume
        # independence between repeated observations from the same source.
        paired = max(spreads, default=None)
        sigma = max(noise, between or 0, paired or 0) * math.sqrt(counts[state])
        if not math.isfinite(sigma) or sigma <= 0:
            raise FloatingPointError("invalid source noise")
        scale = noise / sigma
        observations.append(([x * scale for x in vector], mean(means) * scale))
        details.append(
            dict(
                ids=[r["id"] for r in members],
                contexts=len(contexts),
                vectors_for_state=counts[state],
                paired_sd=paired,
                between_sd=between,
                effective_noise=sigma,
            )
        )
    return observations, details


def _fit(case, policy, group, *, audit=None):
    rows = group["rows"]
    if group["blocked_by"] or group["exact_ids"] or not rows:
        return None
    # The intercept adds len(rows)/variance to a unit prior precision. If the
    # unit term is below floating-point resolution, the normal equations can
    # become singular or return NaN and bypass a plain lower <= 0 check.
    variance = float(policy["noise"]) * float(policy["noise"])
    if not math.isfinite(variance) or variance <= math.ulp(float(len(rows))):
        return None
    target = [1.0] + [0.0] * (len(rows[0][1]) - 1)
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            observations, details = _observations(rows, policy["noise"])
            if audit is not None:
                audit["source_groups"] = details
            fit = transfer(
                observations,
                target,
                [],
                policy["noise"],
                policy["cost"],
            )
    except (ArithmeticError, np.linalg.LinAlgError):
        return None
    if not all(evidence.positive(fit[k]) for k in ("posterior", "sd", "net_lower")):
        return None
    cfg = group["cfg"]
    features = dict(
        hardware=case["hardware"],
        topology=[cfg[k] for k in ("tp", "dp", "pp")],
        operator=cfg.get("operator_sha256"),
        strategy=cfg,
        target=target,
        distances=[v for _, v, _, _ in rows],
        workloads=case["workloads"],
        runtime_proofs=[proof for _, _, _, proof in rows],
        record_sha256=[r["sha256"] for r, _, _, _ in rows],
    )
    if len(details) != len(rows) or any(
        row["paired_sd"] is not None or row["vectors_for_state"] > 1 for row in details
    ):
        features["source_groups"] = details
    content = [
        r["sample"]["canonical_sha256"] for r, *_ in rows if "canonical_sha256" in r["sample"]
    ]
    return dict(
        ids=[r["id"] for r, _, _, _ in rows],
        evidence=[r["sample"]["evidence"] for r, _, _, _ in rows],
        **({"canonical_evidence": content} if content else {}),
        posterior=fit["posterior"],
        sd=fit["sd"],
        net_lower=fit["net_lower"],
        features=features,
    )


def priors(root, case, policy, profile, candidates, *, before=None, _target_vetoes=None):
    """Provide a conservative prior for ranking and calibration when exact evidence is absent."""
    if (
        policy.get("allow_transfer") is not True
        or policy.get("scope") != "service"
        or jc.uses_auxiliary(case)
    ):
        return {}
    evidence.validate_policy(case, profile, policy)
    cutoff = date.fromisoformat(before).isoformat() if before is not None else None
    groups = _groups(_history(root, cutoff), case, policy, profile, candidates, cutoff)
    if _target_vetoes is not None:
        for key, group in groups.items():
            if group["target_vetoes"]:
                _target_vetoes[key] = [
                    dict(
                        id=row["id"],
                        sha256=row["sha256"],
                        decision=row["decision"],
                        role="target_veto",
                        **row["sample"],
                    )
                    for row in group["target_vetoes"]
                ]
    return {key: fit for key, group in groups.items() if (fit := _fit(case, policy, group))}
