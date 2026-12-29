"""Opt-in ranking priors from different, structurally compatible service models."""

from __future__ import annotations

from datetime import date
import hashlib
import math
import re
from pathlib import Path

import numpy as np

import switch_joint_contract as jc
import switch_joint_evidence as evidence
import switch_memory as memory
from switch_joint_contract import protocol_for, target_for, traffic_contract
from switch_planner import transfer
from switch_trial import digest, require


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
    for src, dst in zip(loads, case["workloads"]):
        for key in ("input_tokens", "output_tokens", "batch", "weight"):
            if not evidence.positive(src[key]) or not 0.5 <= src[key] / dst[key] <= 2:
                return None
            vector.append(math.log2(src[key] / dst[key]) / math.sqrt(len(loads)))
    return vector


def _history(root, before):
    """Keep accepted and rejected labels. Do not count a relabelled receipt twice."""
    root = Path(root).resolve()
    history, seen = [], set()
    for row in memory.inventory(root):
        if (
            row["review"] != "adopted"
            or row["category"] not in ("paired", "negative")
            or len(row["samples"]) != 1
            or (before and max(row["available"], row["date"]) >= before)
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


def _groups(history, case, policy, profile, candidates, before):
    """One compatibility and failure gate for live ranking and chronological replay."""
    groups = {}
    for cfg in candidates:
        key = digest(cfg)
        require(key not in groups, "duplicate transfer candidate")
        groups[key] = dict(cfg=cfg, rows=[], blocked_by=[], unverified=[], exact_ids=[])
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
        if blocked and memory._same_joint_target(sample["target"], target):
            # The live exact path excludes this candidate. Replay must not
            # recommend it solely on the strength of a different model.
            group["blocked_by"].append(row["id"])
            continue
        vector = _features(case, policy, profile, group["cfg"], record)
        if vector is None:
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


def _fit(case, policy, group):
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
            fit = transfer(
                [(v, r["sample"]["gain"]) for r, v, _, _ in rows],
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


def priors(root, case, policy, profile, candidates, *, before=None):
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
    return {key: fit for key, group in groups.items() if (fit := _fit(case, policy, group))}
