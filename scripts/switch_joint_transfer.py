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
from types import SimpleNamespace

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


def _cache_exclusion(p, results):
    """Keep the observed source regime separate from the requested hit-rate tolerance."""
    for arm in ("control", "treatment"):
        enabled = p[arm].get("prefix_cache")
        if type(enabled) is not int or enabled not in (0, 1):
            return "cache_state_unverified"
        if not enabled:
            continue
        # Fixed v1 summaries have no cache observations. The switch itself
        # cannot establish whether the measured requests hit a prefix.
        if p["name"] != jc.ARRIVALS:
            return "cache_state_unverified"
        # inventory validated every class, repetition and token count. Preserve
        # its numeric tolerance within a regime, but never borrow a warm round
        # for a zero-hit target or a cold round for a nonzero target.
        for rate, cell in zip(p["traffic"]["cache_targets"], results["cells"]):
            if any((row["cached_tokens"] > 0) != (rate > 0) for row in cell["trace"][arm]):
                return "cache_state_mismatch"
    return None


def _features(case, policy, profile, cfg, record):
    """Return a feature vector or the first failed compatibility check."""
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
        return None, "incomplete_service_protocol"
    if "chunked_prefill" in p and jc.prefill_mode(p) != jc.prefill_mode(case):
        return None, "chunked_prefill_mismatch"
    # Legacy MTP records have no reviewed layer-reuse contract. The same
    # draft width on different physical depths is not the same intervention.
    steps = (case["baseline"].get("mtp"), cfg.get("mtp"))
    if not all(type(value) is int and value >= 0 for value in steps):
        return None, "invalid_mtp_steps"
    if any(steps):
        depth = model["structure"].get("mtp_layers")
        if (
            type(depth) is not int
            or depth != env["structure"].get("mtp_layers")
            or max(steps) > depth
        ):
            return None, "mtp_depth_mismatch"
    if env["model"].casefold() == model["name"].casefold():
        return None, "same_model"
    # A byte-identical weight map can describe different checkpoint revisions.
    if ("weights_sha256" in p) != ("weights_sha256" in policy):
        return None, "checkpoint_evidence_mismatch"
    source_state = p.get("weights_sha256", p["weight_index_sha256"])
    if source_state == policy.get("weights_sha256", model["weight_index_sha256"]):
        return None, "same_checkpoint"
    if p.get("implementation_sha256") != policy.get("implementation_sha256"):
        return None, "implementation_mismatch"
    if p.get("tokenizer_bundle_sha256") != policy.get("tokenizer_bundle_sha256"):
        return None, "tokenizer_mismatch"
    if digest(p["hardware"]) != digest(case["hardware"]) or p["hardware"]["soc"] != env["soc"]:
        return None, "hardware_mismatch"
    if digest(p.get("traffic")) != digest(traffic_contract(case, policy)):
        return None, "traffic_mismatch"
    if digest(p.get("baseline_goals")) != digest(case.get("baseline_goals")):
        return None, "baseline_goals_mismatch"
    if digest(p["control"]) != digest(case["baseline"]):
        return None, "control_mismatch"
    if digest(p["treatment"]) != digest(cfg):
        return None, "treatment_mismatch"
    excluded = _cache_exclusion(p, record["results"])
    if excluded:
        return None, excluded
    if p["output_mode"] != policy["output_mode"]:
        return None, "output_mode_mismatch"
    if p["dominant"] != profile["dominant"]:
        return None, "bottleneck_mismatch"
    if any(p["limits"][k] != policy[k] for k in ("ttft_ratio", "tpot_ratio", "throughput_ratio")):
        return None, "limits_mismatch"
    loads = p["workloads"]
    refs = p["references"]
    if len(loads) != len(case["workloads"]):
        return None, "workload_count_mismatch"
    if (
        not isinstance(refs, list)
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
        return None, "invalid_source_identity"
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
        return None, "environment_mismatch"
    target = evidence.memory_target(case, policy, profile, cfg)
    if env["workload"] == target["workload"]:
        return None, "same_workload_signature"
    # Relax only the joint signature after checking all categorical dimensions above.
    rejected = SimpleNamespace(exclusions=Counter())
    vector = memory._distance(
        target, {"target": dict(env, workload=target["workload"])}, rejected=rejected
    )
    if vector is None:
        (reason,) = rejected.exclusions
        return None, reason
    same_mix = _same_mix(p, case)
    for src, dst in zip(loads, case["workloads"]):
        for key in ("input_tokens", "output_tokens", "batch", "weight"):
            if not evidence.positive(src[key]) or not evidence.positive(dst[key]):
                return None, "invalid_workload"
            ratio = 1 if same_mix and key == "weight" else src[key] / dst[key]
            if not 0.5 <= ratio <= 2:
                return None, "outside_" + key + "_range"
            vector.append(math.log2(ratio) / math.sqrt(len(loads)))
    return vector, None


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


def _review(bundle, runtime, config, weights, tokenizer, before, *, live=False):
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
    # A past cutoff can narrow a live plan's evidence but cannot renew an
    # expired approval. Historical replay tests validity on the target day.
    through = max(today, cutoff) if live and cutoff else cutoff or today
    if reviewed > today or (cutoff and reviewed >= cutoff) or expiry < through:
        return None
    return stack


def _runtime_proof(case, policy, protocol, before, *, live=False):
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
        live=live,
    )
    b = _review(
        bundle,
        new,
        case["model"]["config_sha256"],
        policy.get("weights_sha256"),
        policy.get("tokenizer_bundle_sha256"),
        before,
        live=live,
    )
    return digest([bundle[old], bundle[new]]) if a and a == b else None


def _target_veto(source, target, p, case, policy, *, results, quality_profile=None):
    """Preserve failures across a new review of the unchanged implementation.

    Never use a relaxed identity to borrow a positive gain. A newly supplied
    layer order also cannot erase a rejection from a legacy, untyped PP run.
    """
    normalized = dict(p)
    if quality_profile is not None:
        # Changing a performance objective or a profiling diagnosis cannot
        # repair an output mismatch. Keep every execution and reference pin.
        # This temporary projection is never used to fit or transfer gains.
        normalized["limits"] = {k: policy[k] for k in jc.LIMITS}
        normalized["dominant"] = quality_profile["dominant"]
        normalized.pop("baseline_goals", None)
        if "baseline_goals" in case:
            normalized["baseline_goals"] = case["baseline_goals"]
    # Missing metadata may preserve a veto, never enable a positive prior.
    normalized.setdefault("chunked_prefill", jc.prefill_mode(case))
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
    if memory._same_joint_target(target_for(model, normalized), target):
        return True
    if p["name"] != jc.ARRIVALS:
        return False
    # Tolerance is an acceptance check, not an execution setting. Keep every
    # other arrival pin (including the ordered trace and cache targets) intact.
    # Only an otherwise identical target can recheck its own rejected rounds.
    traffic = p["traffic"]
    tolerance = policy.get("cache_rate_tolerance", 0)
    if digest(traffic["cache_rate_tolerance"]) == digest(tolerance):
        return False
    recheck = dict(normalized, traffic=dict(traffic, cache_rate_tolerance=tolerance))
    if not memory._same_joint_target(target_for(model, recheck), target):
        return False
    try:
        jc.validate_trace(recheck, results)
    except ValueError:
        return False
    return _cache_exclusion(recheck, results) is None


def _without_chunk(cfg):
    return digest({k: v for k, v in cfg.items() if k != "prefill_chunk"})


def _groups(
    history, case, policy, profile, candidates, before, *, live=False, target_only=False, audit=None
):
    """One compatibility and failure gate for live ranking and chronological replay."""
    groups = {}
    idle = {}
    whole_prompt = not jc.prefill_mode(case)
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
        if whole_prompt:
            idle.setdefault(_without_chunk(cfg), []).append(groups[key])
    # A holdout asks about one frozen treatment. Never construct a Cartesian
    # product of candidates and history when ranking live.
    if audit is not None:
        require(len(groups) == 1 and not audit and not live, "invalid source audit")

    def record_reason(key, reason):
        if audit is not None:
            require(key not in audit, "duplicate source disposition")
            audit[key] = reason

    # Current service protocols cannot attest visual execution or the reviewed
    # speculative capability. Do not import either positive or negative labels.
    auxiliary = jc.uses_auxiliary(case)
    if auxiliary and audit is None:
        return groups
    for row in history:
        if before and max(row["available"], row["date"]) >= before:
            continue
        identity = row["id"]
        if auxiliary:
            record_reason(identity, "unsupported_target_auxiliary")
            continue
        record, sample = row["record"], row["sample"]
        p = record["protocol"]
        if jc.uses_auxiliary(p):
            record_reason(identity, "unsupported_source_auxiliary")
            continue
        if p["name"] != protocol_for(case):
            record_reason(identity, "protocol_mismatch")
            continue
        group = groups.get(digest(p["treatment"]))
        blocked = memory._unsafe(row, sample, policy["cost"])
        quality_profile = profile if sample["matched"] is False else None
        # A disabled block length is only a placeholder. Changing it on either
        # arm must not turn a rejected target into an untried experiment. Keep
        # all raw pins for positive transfer and never rewrite the source row.
        if (
            blocked
            and whole_prompt
            and p.get("chunked_prefill") is not True
            and _without_chunk(p["control"]) == _without_chunk(case["baseline"])
        ):
            vetoed = False
            for peer in idle.get(_without_chunk(p["treatment"]), ()):
                if peer is group and digest(p["control"]) == digest(case["baseline"]):
                    continue
                normalized = dict(p, control=case["baseline"], treatment=peer["cfg"])
                target = evidence.memory_target(case, policy, profile, peer["cfg"])
                if _target_veto(
                    sample["target"],
                    target,
                    normalized,
                    case,
                    policy,
                    results=record["results"],
                    quality_profile=quality_profile,
                ):
                    peer["blocked_by"].append(identity)
                    peer["target_vetoes"].append(row)
                    vetoed |= group is None or peer is group
            if vetoed:
                record_reason(identity, "target_veto")
                continue
        if group is None:
            record_reason(identity, "treatment_mismatch")
            continue
        target = evidence.memory_target(case, policy, profile, group["cfg"])
        if sample["target"] == target:
            # prepare() gives exact memory precedence, even if its own gain
            # estimate abstains. A retest is not another cross-model opportunity.
            record_reason(identity, "exact_veto" if blocked else "exact_history")
            group["exact_ids"].append(identity)
            if blocked:
                group["blocked_by"].append(identity)
            continue
        if blocked and _target_veto(
            sample["target"],
            target,
            p,
            case,
            policy,
            results=record["results"],
            quality_profile=quality_profile,
        ):
            group["blocked_by"].append(identity)
            record_reason(identity, "target_veto")
            group["target_vetoes"].append(row)
            continue
        if target_only:
            record_reason(identity, "transfer_disabled")
            continue
        # A newly discovered throughput reversal in a median-only archive
        # applies to its exact target above. Isolate that checkpoint here,
        # without turning a retrospective check into a reviewed rejection
        # for every compatible model. Keep all original vetoes intact.
        if blocked and "pooled_fraction" in row and "pooled" not in record["results"]:
            previous = {k: v for k, v in row.items() if k != "pooled_fraction"}
            if not memory._unsafe(previous, sample, policy["cost"]):
                row = dict(row, calibration_hold=True)
                blocked = False
        vector, exclusion = _features(case, policy, profile, group["cfg"], record)
        if vector is None:
            record_reason(identity, exclusion)
            continue
        if "chunked_prefill" not in p:
            record_reason(identity, "chunked_prefill_unknown")
            if blocked:
                group["blocked_by"].append(identity)
            continue
        pipeline = jc.pipeline_compatibility(case, group["cfg"], p)
        if pipeline != "compatible":
            record_reason(identity, pipeline)
            group["pipeline_exclusions"][identity] = pipeline
            # Missing layout metadata cannot lift an otherwise applicable veto.
            if blocked and pipeline == "pipeline_unknown":
                group["blocked_by"].append(identity)
            continue
        # A missing runtime review must not silently erase a previously applicable veto.
        if blocked:
            group["blocked_by"].append(identity)
        proof = _runtime_proof(case, policy, p, before, live=live)
        if not proof:
            record_reason(identity, "runtime_review_required")
            group["unverified"].append(identity)
            continue
        record_reason(identity, "compatible_veto" if blocked else "compatible")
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
    """Exact empirical bootstrap of the paired ratio of arm medians."""
    require(len(control) == len(treatment), "unpaired wall samples")
    indices, weights = _patterns(len(control))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        a = np.median(np.asarray(control, float)[indices], axis=1)
        b = np.median(np.asarray(treatment, float)[indices], axis=1)
        gains = b / a - 1
        if np.all(gains == gains[0]):
            return 0.0
        center = np.average(gains, weights=weights)
        return float(np.sqrt(np.average((gains - center) ** 2, weights=weights)))


def _checkpoint(row):
    p = row["record"]["protocol"]
    field = "weights_sha256" if "weights_sha256" in p else "weight_index_sha256"
    return field, p[field]


def _source_holds(rows):
    """Uncertainty follows the checkpoint across aliases, contexts and feature vectors."""
    reasons, states = {}, set()
    for row, *_ in rows:
        if row.get("unverified_dispersion"):
            reasons[row["id"]] = "unverified_dispersion"
        elif row.get("calibration_hold"):
            reasons[row["id"]] = "source_review"
        else:
            continue
        states.add(_checkpoint(row))
    return {
        row["id"]: reasons.get(row["id"], "shared_checkpoint")
        for row, *_ in rows
        if _checkpoint(row) in states
    }


def _reference(row):
    sample = row["sample"]
    identity = dict(id=row["id"], sha256=row["sha256"], evidence=sample["evidence"])
    if "canonical_sha256" in sample:
        identity["canonical_sha256"] = sample["canonical_sha256"]
    return identity


def _observations(rows, noise):
    """Whiten context errors while capping the precision contributed by each checkpoint."""
    clusters = {}
    counts = Counter()
    for row, vector, _, _ in rows:
        p = row["record"]["protocol"]
        # A renamed checkpoint or a new answer set is not another model.
        # Different task features may inform slopes, but share one precision budget.
        state = _checkpoint(row)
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
        # inventory replays verified fixed pairs or the aggregate arrival wall.
        # Never use target_noise, effective or a posterior supplied by the source.
        spreads = [r["paired_sd"] for r in members if "paired_sd" in r]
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
    # Compatibility, exact history and hard vetoes apply to the entire set.
    # A pending calibration cannot contribute a likelihood or another alias
    # of the same weights, but is not a failure of an independent checkpoint.
    held = _source_holds(rows)
    held_sources = []
    if held:
        if audit is not None:
            audit["held_sources"] = held
        held_sources = [
            dict(_reference(r), reason=held[r["id"]]) for r, *_ in rows if r["id"] in held
        ]
        rows = [item for item in rows if item[0]["id"] not in held]
    if not rows:
        if audit is not None:
            audit["fit_status"] = (
                "unverified_dispersion"
                if "unverified_dispersion" in held.values()
                else "source_review"
            )
        return None
    # The intercept adds len(rows)/variance to a unit prior precision. If the
    # unit term is below floating-point resolution, the normal equations can
    # become singular or return NaN and bypass a plain lower <= 0 check.
    variance = float(policy["noise"]) * float(policy["noise"])
    if not math.isfinite(variance) or variance <= math.ulp(float(len(rows))):
        if audit is not None:
            audit["fit_status"] = "unstable_variance"
        return None
    target = [1.0] + [0.0] * (len(rows[0][1]) - 1)
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            observations, details = _observations(rows, policy["noise"])
            if audit is not None:
                audit["source_groups"] = details
                audit["train_ids"] = [row["id"] for row, *_ in rows]
            fit = transfer(
                observations,
                target,
                [],
                policy["noise"],
                policy["cost"],
            )
    except (ArithmeticError, np.linalg.LinAlgError):
        if audit is not None:
            audit["fit_status"] = "unstable_fit"
        return None
    if not all(evidence.positive(fit[k]) for k in ("posterior", "sd", "net_lower")):
        if audit is not None:
            audit["fit_status"] = "insufficient_gain"
        return None
    if audit is not None:
        audit["fit_status"] = "recommended"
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
        **({"held_sources": held_sources} if held_sources else {}),
        **({"canonical_evidence": content} if content else {}),
        posterior=fit["posterior"],
        sd=fit["sd"],
        net_lower=fit["net_lower"],
        features=features,
    )


def priors(
    root, case, policy, profile, candidates, *, before=None, _target_vetoes=None, _reviews=None
):
    """Provide a conservative prior for ranking and calibration when exact evidence is absent."""
    target_only = policy.get("allow_transfer") is not True
    if target_only and _target_vetoes is None:
        return {}
    if policy.get("scope") != "service" or jc.uses_auxiliary(case):
        return {}
    evidence.validate_policy(case, profile, policy)
    cutoff = date.fromisoformat(before).isoformat() if before is not None else None
    history = _history(root, cutoff)
    groups = _groups(
        history,
        case,
        policy,
        profile,
        candidates,
        cutoff,
        live=True,
        target_only=target_only,
    )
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
    if target_only:
        return {}
    by_id = {r["id"]: r for r in history}
    result = {}
    for key, group in groups.items():
        audit = {}
        fit = _fit(case, policy, group, audit=audit)
        if fit is not None:
            result[key] = fit
        elif _reviews is not None:
            # Abstentions and vetoes are still dependencies. Some vetoes
            # (missing runtime proof or PP layout) have no feature vector.
            ids = dict.fromkeys(r["id"] for r, *_ in group["rows"])
            ids.update(dict.fromkeys(group["blocked_by"]))
            if ids:
                held = audit.get("held_sources", {})
                _reviews[key] = dict(
                    fit_status=audit.get("fit_status", "not_run"),
                    blocked_by=group["blocked_by"],
                    held_sources=[
                        dict(_reference(by_id[k]), reason=reason) for k, reason in held.items()
                    ],
                    remaining=[_reference(by_id[k]) for k in ids if k not in held],
                )
    return result
