"""Opt-in ranking priors from different, structurally compatible service models."""

from __future__ import annotations

from datetime import date
import hashlib
import math
from pathlib import Path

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


def priors(root, case, policy, profile, candidates, *, before=None):
    """Provide a conservative prior for ranking and calibration when exact evidence is absent."""
    if policy.get("allow_transfer") is not True or policy.get("scope") != "service":
        return {}
    evidence.validate_policy(case, profile, policy)
    cutoff = date.fromisoformat(before).isoformat() if before is not None else None
    pool = {digest(c): c for c in candidates}
    groups, blocked, seen = {}, set(), set()
    for row in memory.inventory(root):
        if (
            row["review"] != "adopted"
            or row["category"] not in ("negative", "paired")
            or len(row["samples"]) != 1
            or cutoff
            and max(row["available"], row["date"]) >= cutoff
        ):
            continue
        sample = row["samples"][0]
        if not sample["target"]["workload"].startswith("joint-service-"):
            continue
        path = Path(root) / ".agents/experiments" / (row["id"] + ".yaml")
        require(
            not path.is_symlink() and path.resolve().is_relative_to(Path(root).resolve()),
            "nonlocal transfer record",
        )
        text = path.read_text(encoding="utf-8")
        require(
            hashlib.sha256(text.encode()).hexdigest() == row["sha256"], "changed transfer record"
        )
        record = memory.lessons.mapping(text, path.name)
        p = record.get("protocol", {})
        if not isinstance(p, dict) or p.get("name") != protocol_for(case):
            continue
        key = digest(p["treatment"])
        if key not in pool:
            continue
        require(sample["evidence"] not in seen, "duplicate joint transfer measurement")
        seen.add(sample["evidence"])
        vector = _features(case, policy, profile, pool[key], record)
        if vector is None:
            continue
        if (
            row["category"] == "negative"
            or not sample["matched"]
            or sample["gain"] <= policy["cost"]
        ):
            blocked.add(key)
        else:
            groups.setdefault(key, []).append((row["id"], sample, vector))
    result = {}
    for key, rows in groups.items():
        if key in blocked:
            continue
        target = [1.0] + [0.0] * (len(rows[0][2]) - 1)
        fit = transfer(
            [(v, s["gain"]) for _, s, v in rows], target, [], policy["noise"], policy["cost"]
        )
        if fit["net_lower"] <= 0:
            continue
        cfg = pool[key]
        features = dict(
            hardware=case["hardware"],
            topology=[cfg[k] for k in ("tp", "dp", "pp")],
            operator=cfg.get("operator_sha256"),
            strategy=cfg,
            target=target,
            distances=[v for _, _, v in rows],
            workloads=case["workloads"],
        )
        result[key] = dict(
            ids=[name for name, _, _ in rows],
            evidence=[s["evidence"] for _, s, _ in rows],
            posterior=fit["posterior"],
            sd=fit["sd"],
            net_lower=fit["net_lower"],
            features=features,
        )
    return result
