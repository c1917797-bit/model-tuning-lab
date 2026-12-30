"""Rebuild switch priors from reviewed experiment records. No device or network actions."""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import date, datetime, timedelta
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import switch_joint_contract as jc
import switch_arrival_tail as tail
import switch_pair_risk as risk
import lesson_review
import skill_evolution as lessons
from switch_planner import transfer
from switch_trial import digest, require

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ("architecture", "soc", "tp", "dtype", "framework", "workload", "strategy")
AXES = ("knob", "batch", "input_tokens", "output_tokens")
SIZE = ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads")
LAYOUT = ("linear_layers", "full_layers", "num_experts", "mtp_layers")
HEADS = (
    "head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_key_head_dim",
    "linear_value_head_dim",
    "linear_conv_kernel_dim",
)
SHA = re.compile("[0-9a-f]{64}")
SCHEMA = "switch-observation/v1"
_NON_SERVICE = re.compile(
    r"(?<![a-z0-9])(?:offline|synthetic|fixture|demo|simulated|teaching|cpu)(?![a-z0-9])",
    re.I,
)


def require_service_data(*records):
    """Reject explicit non-service provenance before narrowing any raw or reviewed record."""
    flags = {"synthetic", "synthetic_trace", "fixture", "demo", "offline", "simulated", "teaching"}
    labels = {
        "scope",
        "training_scope",
        "mode",
        "source",
        "protocol",
        "model",
        "workload",
        "soc",
        "framework",
    }

    def check(obj, named=False):
        if isinstance(obj, dict):
            for key, value in obj.items():
                # Candidate names and transfer-cost indexes are user-defined identifiers.
                name = "" if named else str(key).strip().casefold()
                if name in flags:
                    require(value is False, "non-fixture service evidence required")
                if name in ("scope", "training_scope"):
                    require(isinstance(value, str) and value.strip(), "invalid service scope")
                if name in labels and isinstance(value, str):
                    require(not _NON_SERVICE.search(value), "non-fixture service scope required")
                if isinstance(value, (dict, list, tuple)):
                    check(value, name in ("candidates", "transfer_cost"))
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                check(value)

    check(records)


def require_joint_bindings(hardware, workloads, binding):
    """An offline planning placeholder is a digest too, but cannot bind a service."""
    empty = {"0" * 64, digest(["unbound", hardware])}
    empty.update(digest(["unbound", w]) for w in workloads)
    require(
        len(binding["references"]) == len(workloads)
        and all(
            isinstance(v, str) and SHA.fullmatch(v) and v not in empty
            for v in (
                binding["runtime_sha256"],
                binding.get("attestation_sha256"),
                binding.get("profile_sha256"),
                *binding["references"],
            )
        ),
        "unbound service runtime, profile, attestation or workload references",
    )


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _target(target):
    require(
        isinstance(target, dict) and set(target) - {"structure"} == {"model", *SCOPE, *AXES},
        "incomplete or unknown target dimensions",
    )
    for key in ("model", *SCOPE, *AXES):
        x = target[key]
        if key == "tp" or key in AXES:
            require(type(x) is int and 0 < x <= 2**40, "invalid target size: " + key)
        else:
            require(
                isinstance(x, str)
                and x.strip() == x
                and 0 < len(x) <= 256
                and x.casefold() not in ("unknown", "none", "n/a"),
                "missing " + key,
            )
    if "structure" in target:
        # Consume only bounded numeric descriptors from switch_arch.inspect_config.
        s = target["structure"]
        require(
            isinstance(s, dict)
            and {*SIZE, *LAYOUT} <= set(s) <= {*SIZE, *LAYOUT, *HEADS}
            and all(
                type(v) is int and (0 if k in LAYOUT else 1) <= v <= 2**30 for k, v in s.items()
            ),
            "invalid structure descriptors",
        )
        require(
            s["linear_layers"] + s["full_layers"] == s["num_hidden_layers"]
            and s["num_attention_heads"] % s["num_key_value_heads"] == 0,
            "inconsistent attention layout",
        )
    return deepcopy(target)


def _hashes(record):
    for entry in record.get("artifacts", []):
        value = (
            entry.get("sha256")
            if isinstance(entry, dict)
            else entry.partition(":")[2]
            if isinstance(entry, str) and entry.startswith(("sha256:", "receipt-sha256:"))
            else None
        )
        if isinstance(value, str) and SHA.fullmatch(value):
            yield value


def _protocol_name(record):
    protocol = record.get("protocol")
    return protocol.get("name") if isinstance(protocol, dict) else None


def attach(record, target, *, gain, matched, evidence):
    """Prepare a reviewed paired measurement for switch_record.write_new. No implicit approval."""
    require(
        record.get("schema") == "model-tuning-experiment/v1"
        and record.get("status") == "completed"
        and record.get("decision") in lessons.TERMINAL,
        "need a completed experiment",
    )
    target = _target(target)
    labels = " ".join(
        str(s)
        for s in (
            target["workload"],
            target["model"],
            target["soc"],
            record.get("scope"),
            record.get("training_scope"),
            record.get("protocol"),
        )
    )
    require(
        not any(record.get(k) for k in ("synthetic", "fixture", "demo", "switch_memory"))
        and not target["soc"].casefold().startswith("cpu")
        and not re.search(
            r"(?<![a-z0-9])(demo|fixture|synthetic|simulated|teaching|cpu[-_]reference)"
            r"(?![a-z0-9])",
            labels,
            re.I,
        ),
        "unusable measurement",
    )
    require(isinstance(evidence, str) and evidence in set(_hashes(record)), "unbound evidence")
    require(
        _finite(gain) and gain > -1 and type(matched) is bool,
        "gain must be a ratio and matched a boolean",
    )
    require(matched or record["decision"] != "accepted", "acceptance contradicts correctness")
    protocol = record.get("protocol", {})
    protocol_name = _protocol_name(record)
    if protocol_name in ("paired-stream-v1", jc.PROTOCOL, jc.ARRIVALS):
        require_service_data(record, target)
        require(evidence != "0" * 64, "unbound service evidence")
    if target["workload"].startswith("joint-") or str(protocol_name).startswith("joint-"):
        require(
            protocol_name in (jc.PROTOCOL, jc.ARRIVALS) and protocol.get("scope") == "service",
            "unrecognized joint protocol",
        )
        require_joint_bindings(protocol["hardware"], protocol["workloads"], protocol)
        data = record["results"]
        if "scope" in data or "request_sha256" in data:
            require(
                data.get("scope") == protocol["scope"]
                and data.get("request_sha256") == protocol["request_sha256"],
                "mismatched service observation scope or request",
            )
        rows = data["cells"]
        jc.validate_goals(protocol)
        require(
            record["environment"] == target
            and target["workload"].startswith("joint-service-")
            and target == jc.target_for(dict(target, name=target["model"]), protocol)
            and evidence != "0" * 64
            and data["evidence"] == evidence
            and data["candidate"] == digest(protocol["treatment"])
            and rows
            and [r["workload"] for r in rows] == protocol["workloads"]
            and all(_finite(r["workload"]["weight"]) and r["workload"]["weight"] > 0 for r in rows)
            and matched == (not data["hard_failures"]),
            "inconsistent joint experiment",
        )
        mixed = protocol_name == jc.ARRIVALS
        if mixed:
            jc.validate_trace(protocol, data)
        else:
            require(
                "wall" not in data and all("trace" not in r for r in rows),
                "arrival evidence in fixed batch",
            )
        # Older fixed-batch records only registered an execution identity.
        # If a content pin exists, require both independent artifact bindings.
        if mixed or "content_sha256" in data:
            content = data.get("content_sha256")
            require(
                isinstance(content, str)
                and content not in (evidence, "0" * 64)
                and content in set(_hashes(record)),
                "unbound or reused joint content",
            )
        if "paired_rates_sha256" in protocol or "paired_rates" in data:
            from switch_target_update import check_rates, rates_pin

            require(
                not mixed
                and "content_sha256" in data
                and data.get("scope") == "service"
                and "request_sha256" in data,
                "unbound fixed paired rates",
            )
            check_rates(data, protocol.get("repetitions"))
            require(
                protocol.get("paired_rates_sha256") == rates_pin(data),
                "changed paired rates or receipt",
            )
        scores = jc.summarize(
            rows, protocol["limits"], protocol.get("baseline_goals"), data.get("wall")
        )
        if "pooled_sha256" in protocol or "pooled" in data:
            require(matched and "pooled" in data, "unverified pooled results")
            panel, _ = risk.joint(
                rows,
                protocol["limits"],
                protocol.get("baseline_goals"),
                fixed=data.get("paired_rates"),
                wall=data.get("wall"),
            )
            require(
                digest(data["pooled"]) == protocol.get("pooled_sha256") == digest(panel),
                "changed pooled rates or targets",
            )
            risk.constrain(scores, panel)
        if "arrival_tail_sha256" in protocol or "arrival_tail" in data:
            require(mixed and matched and "pooled" in data, "unexpected arrival tail")
            tail.audit(scores, protocol, data)
        passed = matched and min(scores["margins"]) >= 0
        if not matched:
            scores["margins"] = None
        require(
            data["gain"] == gain == scores["gain"]
            and all(
                data[k] == v
                for k, v in scores.items()
                if mixed or "baseline_goals" in protocol or k in data
            )
            and data["screening_pass"] is passed
            and (record["decision"] != "accepted" or passed),
            "changed gain or failed joint screen",
        )
    if isinstance(protocol, dict) and protocol.get("name") == "paired-stream-v1":
        data, env = record["results"], record["environment"]
        pins = [protocol["case_sha256"]]
        if "evidence" in data:
            pins.append(data["evidence"])
        require(
            all(isinstance(v, str) and SHA.fullmatch(v) and v != "0" * 64 for v in pins),
            "unbound service protocol or receipt",
        )
        for field in (
            "model",
            "architecture",
            "soc",
            "tp",
            "dtype",
            "framework",
            "batch",
            "input_tokens",
            "output_tokens",
            "structure",
        ):
            require(target.get(field) == env.get(field), "service environment mismatch")
        require(
            target["workload"].startswith(env["workload"] + ":")
            and SHA.fullmatch(target["workload"].rsplit(":", 1)[-1])
            and data["training_scope"] == protocol["name"]
            and data["case_sha256"] == protocol["case_sha256"],
            "unbound service protocol",
        )
        control, treatment = (data[key]["throughput_tps"] for key in ("control", "treatment"))
        require(
            all(_finite(x) and x > 0 for x in (control, treatment))
            and data["gain"] == gain
            and math.isclose(treatment / control - 1, gain, abs_tol=1e-12)
            and matched == (not data["hard_failures"]),
            "inconsistent service observation",
        )
        require(
            record["decision"] != "accepted" or data["screening_pass"] is True,
            "failed service screen cannot be accepted",
        )
    result = deepcopy(record)
    result["switch_memory"] = dict(
        schema=SCHEMA, target=target, gain=gain, matched=matched, evidence=evidence
    )
    return result


def _stable(record):
    """Decode the two layouts of the repository's paired Stable30 workload table."""
    env, protocol = record["environment"], record["protocol"]
    steady = record["results"]["steady"]
    inputs = protocol.get("inputs") or protocol["workloads"]
    lengths = inputs.get("per_request") or inputs["input_per_request"]
    output = inputs.get("output") or inputs["output_per_request"]
    require(
        steady["token_mismatches"] == 0 and steady["compared_tokens"] > 0, "missing matching tokens"
    )
    runtime = env["framework_versions"]
    framework = (
        f"vllm={runtime['vllm']}|vllm_ascend={runtime['vllm_ascend']}"
        f"|cann={env['cann_driver_firmware']['cann']}"
    )
    table = steady.get("workloads", steady)
    evidence = next(_hashes(record), None)
    require(evidence is not None, "missing archive reference")
    for key, length, batch in (
        ("b4s", 4096, 1),
        ("b4b", 4096, 32),
        ("b8s", 8192, 1),
        ("b8b", 8192, 32),
    ):
        item = table[key]
        require(
            length in lengths
            and batch in inputs["batch"]
            and item["pairs"] >= 2
            and _finite(item["gain_pct"]),
            "invalid workload",
        )
        # Older records lack an independently checked architecture descriptor.
        # No cross-model learning is allowed from these rows.
        target = dict(
            model=env["model"],
            architecture="qwen3_8",
            soc=env["hardware_topology"]["soc"],
            tp=env["runtime_topology"]["tp"],
            dtype=env["dtype_or_quantization"],
            framework=framework,
            workload="offline-batch",
            strategy="stable30",
            knob=1,
            batch=batch,
            input_tokens=length,
            output_tokens=output,
        )
        yield dict(
            target=_target(target),
            gain=item["gain_pct"] / 100,
            matched=True,
            evidence=evidence,
            same_model_only=True,
        )


def _samples(record):
    if "switch_memory" in record:
        base = dict(record)
        obs = base.pop("switch_memory")
        require(obs["schema"] == SCHEMA, "unsupported observation")
        verified = attach(
            base, obs["target"], gain=obs["gain"], matched=obs["matched"], evidence=obs["evidence"]
        )
        sample = verified["switch_memory"]
        name = _protocol_name(record)
        if name == "paired-stream-v1":
            canonical = record["results"].get("evidence")
            require(
                isinstance(canonical, str) and SHA.fullmatch(canonical),
                "missing canonical service receipt",
            )
            sample = dict(sample, canonical_sha256=canonical)
        elif name in (jc.PROTOCOL, jc.ARRIVALS) and "content_sha256" in record["results"]:
            sample = dict(sample, canonical_sha256=record["results"]["content_sha256"])
        return [sample]
    if (
        record.get("environment", {}).get("model") == "Qwen3.8-27B"
        and "stable30" in str(record.get("results", {}).get("candidate", "")).lower()
    ):
        return list(_stable(record))
    return []


def _screening(record):
    """Keep limited screening observations visible without generating labels from them."""
    data = record.get("results", {})
    if not isinstance(data, dict):
        return []
    boundary = data.get("boundary")
    if isinstance(boundary, dict) and boundary.get("byte_equal_count") == 0:
        return [dict(setting=v, strategy="row-cut", matched=False) for v in boundary["rows"]]
    paired = data.get("paired_medians_s", {})
    if paired:
        return [
            dict(
                side=side,
                setting=a["batch"],
                strategy="engine-batch",
                matched=a["matched"],
                gain=a["control"] / a["treatment"] - 1,
            )
            for side, arms in paired.items()
            for a in arms
        ]
    points = data.get("steady", {}).get("target", [])
    if isinstance(points, list):
        return [
            dict(
                side="target",
                setting=a["barriers"],
                strategy="barriers",
                matched=a["byte_equal"],
                gain=a["gain_pct"] / 100,
            )
            for a in points
            if isinstance(a, dict) and "barriers" in a
        ]
    return []


def report_day(before):
    """Last observable day in an exclusive report window, never a future day."""
    today = date.today()
    if not before:
        return today
    boundary = date.fromisoformat(before)
    require(boundary > date.min, "empty review window")
    return min(today, boundary - timedelta(days=1))


def known_before(row, day):
    """Both the experiment and its approval precede a prediction; expiry is inclusive."""
    return row["dated"] and max(row["available"], row["date"]) < day <= row["review_by"]


def _joint_uncertainty(data, protocol):
    """Only verified repeats can support a precision estimate. Preserve negative reviews."""
    meta = {}
    if "calibration" in data:
        fit = data["calibration"]
        if (
            not isinstance(fit, dict)
            or fit.get("route") != "review_candidate"
            or not _finite(fit.get("net_lower"))
            or fit["net_lower"] <= 0
        ):
            meta["calibration_hold"] = True
    if "paired_rates" not in data and "wall" not in data:
        # A legacy hand-reviewed summary can predate uncertainty reporting.
        # Once the engine recorded an update, dropping the underlying pairs
        # cannot convert it to high-confidence evidence at configured noise.
        if "calibration" in data or "request_sha256" in data:
            meta["unverified_dispersion"] = True
        return meta
    from switch_target_update import replay_noise

    # Older approvals used only arm medians. Recheck the underlying repeats
    # before allowing an optimistic source to influence a different target.
    pooled, pooled_gain = risk.joint(
        data["cells"],
        protocol["limits"],
        protocol.get("baseline_goals"),
        fixed=data.get("paired_rates"),
        wall=data.get("wall"),
    )
    if pooled["throughput_margin"] < 0:
        meta["calibration_hold"] = True
    meta["pooled_fraction"] = [pooled_gain.numerator, pooled_gain.denominator]
    try:
        sd = replay_noise(data)["paired_sd"]
        if not _finite(sd) or sd < 0:
            raise FloatingPointError
        meta["paired_sd"] = sd
    except ArithmeticError:
        meta["unverified_dispersion"] = True
    return meta


def inventory(root=ROOT, *, _archive_at=None):
    """Verify one snapshot. Only internal replay may request expired training intervals."""
    root = Path(root)
    ledger = lessons.mapping((root / lesson_review.LEDGER).read_text(encoding="utf-8"), "ledger")
    registry = lessons.mapping(
        (root / ".agents/skills.registry.yaml").read_text(encoding="utf-8"), "registry"
    )
    skills = {e["id"] for e in registry["skills"] if e["status"] not in ("retired", "deprecated")}
    records, items = {}, {}
    for path in sorted((root / ".agents/experiments").glob("exp-*.yaml")):
        require(
            not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
            "nonlocal experiment",
        )
        text = path.read_text(encoding="utf-8")
        rec = lessons.mapping(text, path.name)
        require(rec["id"] == path.stem, "experiment identity mismatch")
        records[path.stem] = rec
        items[path.stem] = dict(sha256=hashlib.sha256(text.encode()).hexdigest())
    today = date.today()
    end = today if _archive_at is None else min(today, _archive_at)
    # Validate adoption, backlinks, hashes and current governance together.
    # For replay only, apply expiry below at the observation and prediction
    # dates, so yesterday's training set does not depend on today's clock.
    states = lesson_review.classify(
        items, ledger, today if _archive_at is None else date.min, skills
    )
    events = {k: datetime.strptime(k.split("-")[1], "%Y%m%d").date() for k in records}
    out = []
    for key, rec in records.items():
        event = events[key]
        state = states[key]
        entry = ledger.get(key, {})
        children = entry.get("related", [])
        members = [entry, *(ledger[child] for child in children)]
        # A grouped approval cannot precede a child or outlive its review.
        dated = all(item.get("reviewed_on") for item in members)
        available = max(
            event,
            *(events[child] for child in children if child in events),
            *(
                date.fromisoformat(item["reviewed_on"]) if item.get("reviewed_on") else today
                for item in members
            ),
        )
        expiry = (
            min(date.fromisoformat(item["review_by"]) for item in members) if entry else date.min
        )
        decision = rec.get("decision")
        decision = decision if decision in lessons.TERMINAL else "review"
        row = dict(
            id=key,
            sha256=items[key]["sha256"],
            review=state,
            decision=decision,
            date=event.isoformat(),
            available=available.isoformat(),
            dated=dated,
            review_by=expiry.isoformat(),
            samples=[],
            category="review",
            reason="unsupported protocol or incomplete evidence",
        )
        if available > end:
            row["reason"] = "future experiment or review"
        elif state != "adopted":
            row["reason"] = "review: " + state
        elif expiry < available:
            row["reason"] = "no valid review interval"
        elif rec.get("status") == "completed" and decision in ("accepted", "rejected"):
            row["samples"] = _samples(rec)
            protocol = _protocol_name(rec)
            if (
                len(row["samples"]) == 1
                and row["samples"][0]["matched"]
                and protocol in (jc.PROTOCOL, jc.ARRIVALS, "paired-stream-v1")
            ):
                # Only after _samples replays the original signed floating-point
                # score. Do not copy derived comparison data into sample pins.
                row["comparison_rates"] = jc.gain_basis(
                    rec["results"], paired_stream=protocol == "paired-stream-v1"
                )
                if protocol in (jc.PROTOCOL, jc.ARRIVALS):
                    row.update(_joint_uncertainty(rec["results"], rec["protocol"]))
            if decision == "rejected":
                row.update(category="negative", reason="reviewed rejection")
            elif row["samples"]:
                row.update(category="paired", reason="reviewed matched pairs")
        if decision in ("rejected", "failed", "inconclusive") or state == "pending":
            row["limitations"] = rec.get("decision_reason", rec.get("scope"))
        row["screening_only"] = _screening(rec)
        row["boundaries"] = [
            dict(case=b["case"], decision=b["decision"])
            for b in rec.get("results", {}).get("boundary", []) or []
            if isinstance(b, dict) and "case" in b and "decision" in b
        ]
        out.append(row)
    return out


def _skip(counts, reason, n=1):
    if counts is not None and n:
        counts.exclusions[reason] += n


def _distance(target, row, *, rejected=None):
    src = row["target"]
    if any(src[k] != target[k] for k in SCOPE):
        return _skip(rejected, "scope_mismatch")
    cross = src["model"] != target["model"]
    if cross and row.get("same_model_only"):
        return _skip(rejected, "same_model_only")
    a, b = src.get("structure"), target.get("structure")
    if (a is None) != (b is None) or (cross and not a):
        return _skip(rejected, "missing_structure")
    structure = []
    if a:
        # Check discrete topology and optional head layouts before comparing sizes.
        if (
            set(a) != set(b)
            or any(bool(a[k]) != bool(b[k]) for k in LAYOUT)
            or any(a.get(k) != b.get(k) for k in HEADS)
            or (not cross and a != b)
        ):
            return _skip(rejected, "incompatible_layout")
        share = (
            a["linear_layers"] / a["num_hidden_layers"]
            - b["linear_layers"] / b["num_hidden_layers"]
        )
        if abs(share) > 0.25:
            return _skip(rejected, "linear_layer_share")
        structure = [math.log2(a[k] / b[k]) for k in SIZE]
        structure.extend(
            (
                share,
                *(math.log2(a[k] / b[k]) if a[k] else 0.0 for k in ("num_experts", "mtp_layers")),
            )
        )
    relative = [math.log2(src[k] / target[k]) for k in AXES]
    if max(map(abs, relative + structure)) > 1:
        return _skip(rejected, "outside_scale_range")
    return [1.0, 0.15 * cross, *relative, *structure]


def _identities(sample):
    """A re-serialized service receipt still represents one measurement."""
    return {sample["evidence"], sample.get("canonical_sha256", sample["evidence"])}


def _same_joint_target(source, target):
    """Only the display name may differ. Never drop the frozen joint signature."""
    return target["workload"].startswith("joint-service-") and source == dict(
        target, model=source["model"]
    )


def gain_flags(row, sample, cost):
    """One decision for exact history, transfer vetoes, and paid holdout buckets."""
    matched = sample["matched"]
    if matched and "comparison_rates" in row:
        gain = jc.comparison_gain(row["comparison_rates"])
        if "pooled_fraction" in row:
            gain = min(gain, Fraction(*row["pooled_fraction"]))
        cost = Fraction(str(cost))
    else:
        gain = sample["gain"]
    no_net = matched and gain <= cost
    return dict(
        unsafe_or_unprofitable=row["category"] == "negative" or not matched or no_net,
        no_net_gain=no_net,
        nonpositive_gain=matched and gain <= 0,
    )


def _unsafe(row, sample, cost):
    return gain_flags(row, sample, cost)["unsafe_or_unprofitable"]


def _estimate(rows, target, before, exclude, probes, cost, noise, *, _fold=None):
    target = _target(target)
    require(_finite(noise) and noise > 0 and _finite(cost) and cost >= 0, "invalid noise or cost")
    require(
        not isinstance(probes, str) and not isinstance(exclude, str), "use lists of experiment IDs"
    )
    probe_ids, excluded = set(probes), set(exclude)
    require(
        len(probe_ids) == len(probes) and not probe_ids.intersection(excluded),
        "duplicated or excluded probe",
    )
    require(excluded.issubset({r["id"] for r in rows}), "unknown exclusion")
    held = {
        key for r in rows if r["id"] in excluded for s in r["samples"] for key in _identities(s)
    }
    as_of = date.fromisoformat(before).isoformat() if before is not None else None
    cutoff = as_of
    observed = [r for r in rows if r["id"] in probe_ids]
    require(len(observed) == len(probe_ids), "unknown probe")
    require(
        not cutoff or all(known_before(r, cutoff) for r in observed),
        "probe outside requested cutoff",
    )
    for r in observed:
        cutoff = min(cutoff or r["date"], r["date"])
    candidates, measured, blocked, seen = [], [], [], set()
    rejected_probes = []
    exact_veto = False
    sources = {}
    for r in rows:
        is_probe = r["id"] in probe_ids
        available = max(r["available"], r["date"])
        if r["id"] in excluded or (as_of and not known_before(r, as_of)):
            continue
        # A probe freezes the fit, not safety decisions. Even an accepted
        # observation can lose money under the current cost threshold.
        after_probe = not is_probe and cutoff is not None and available >= cutoff
        options = []
        for sample in r["samples"]:
            if not _identities(sample).isdisjoint(held):
                _skip(_fold, "held_measurement")
                continue
            alias = target["workload"].startswith("joint-service-") and sample["target"] != target
            if alias and (is_probe or not _same_joint_target(sample["target"], target)):
                _skip(_fold, "different_service_contract")
                continue
            if (alias or after_probe) and not _unsafe(r, sample, cost):
                _skip(_fold, "veto_only_source")
                continue
            # An alias may preserve an exact veto. A renamed model alone
            # cannot supply a fresh positive or a target-side probe.
            f = _distance(target, dict(sample, target=target) if alias else sample, rejected=_fold)
            if f is None:
                continue
            d = sum(x * x for x in f[1:])
            if (is_probe or after_probe or r["category"] == "negative") and d != 0:
                _skip(_fold, "requires_exact_match")
                continue
            options.append((d, f, sample, alias or after_probe))
        require(not is_probe or options, "unreviewed or unmatched probe")
        if not options:
            continue
        # Multiple workloads from one archive are correlated. Use the closest once.
        _skip(_fold, "correlated_alternative", len(options) - 1)
        dist, features, sample, veto_only = min(options, key=lambda x: (x[0], x[1]))
        identities = _identities(sample)
        require(identities.isdisjoint(seen), "duplicate measurement across experiments")
        seen.update(identities)
        detail = dict(
            id=r["id"],
            sha256=r["sha256"],
            distance=dist,
            features=features,
            role="probe" if is_probe else "history",
            decision=r["decision"],
            **sample,
        )
        flags = gain_flags(r, sample, cost)
        sources[r["id"]] = r
        if veto_only or not sample["matched"] or r["category"] == "negative":
            if _fold is not None:
                _fold.vetoes.append(r["id"])
                _skip(_fold, "veto_only")
            blocked.append(detail)
            if is_probe and flags["nonpositive_gain"]:
                rejected_probes.append(detail)
        elif is_probe:
            measured.append(detail)
        else:
            candidates.append(detail)
            if _fold is not None:
                _fold.training.append(r["id"])
                if dist == 0 and flags["no_net_gain"]:
                    _fold.vetoes.append(r["id"])
        if dist == 0 and flags["no_net_gain"]:
            exact_veto = True
    result = dict(
        route="review",
        prior=None,
        posterior=None,
        sd=None,
        net_lower=None,
        cost=cost,
        noise=noise,
        default_gain=0.0,
        nearest_gain=None,
        reasons=[],
        before=cutoff,
        scope="structure-aware" if "structure" in target else "same-model-only",
        evidence=candidates + measured + blocked,
        deployment_permitted=False,
    )
    if candidates:
        nearest = min(candidates, key=lambda x: x["distance"])
        result.update(nearest_gain=nearest["gain"], nearest_id=nearest["id"])
    else:
        result["reasons"].append("no compatible reviewed prior")
    # A rejected probe can still report a valid negative measurement. A
    # correctness failure has no usable gain, even if its timings look good.
    probes_used = measured + rejected_probes
    if candidates or probes_used:
        used = [sources[r["id"]] for r in candidates + probes_used]
        # Joint exact history and probes describe the same frozen comparison.
        # Use a common conservative floor, without multiplying probe support.
        effective = max(noise, max(r.get("paired_sd", 0) for r in used))
        if effective > noise:
            result["effective_noise"] = effective
        held = any(r.get("calibration_hold") for r in used)
        missing = any(r.get("unverified_dispersion") for r in used)
        design = [(r["features"], r["gain"]) for r in candidates]
        gains = [r["gain"] for r in probes_used]
        # A first target probe with no usable history updates the unit-variance
        # zero-mean model. Keep prior=None to distinguish it from a fitted zero.
        vector = [1.0] + [0.0] * (len(design[0][0]) - 1) if design else [1.0]
        try:
            estimate = None if missing else transfer(design, vector, gains, effective, cost)
        except ArithmeticError:
            estimate = None
        if missing:
            result["reasons"].append("unverified historical dispersion")
        elif (
            not estimate
            or not all(_finite(estimate[k]) for k in ("prior", "posterior", "sd", "net_lower"))
            or estimate["sd"] <= 0
        ):
            # Keep the original evidence and apply rejection rules below even
            # if no meaningful posterior could be computed.
            result["reasons"].append("unstable transfer fit")
        elif held and estimate["net_lower"] > 0:
            result["reasons"].append("source calibration requires review")
        else:
            if candidates:
                result["prior"] = estimate["prior"]
            result.update({k: estimate[k] for k in ("posterior", "sd", "net_lower")})
            if result["net_lower"] > 0:
                result["route"] = "probe"
            else:
                result["reasons"].append("insufficient net lower bound")
    if blocked or exact_veto:
        result["route"] = "avoid"
        result["reasons"].append("matched rejection, failed correctness or nonpositive net gain")
    return result


def recommend(target, *, root=ROOT, before=None, exclude=(), probes=(), cost=0.0, noise=0.10):
    """Advise on one candidate. probes names separately reviewed target experiments."""
    return _estimate(inventory(root), target, before, exclude, probes, cost, noise)


def recommend_many(targets, *, root=ROOT, before=None, costs=None, noise=0.10):
    """Evaluate every candidate in order against one immutable in-memory snapshot."""
    targets = list(targets)
    if costs is None:
        costs = [0.0] * len(targets)
    require(
        isinstance(costs, list)
        and len(costs) == len(targets)
        and all(_finite(c) and c >= 0 for c in costs),
        "one valid cost per target required",
    )
    require(_finite(noise) and noise > 0, "invalid noise")
    snapshot = inventory(root)
    return [
        _estimate(snapshot, target, before, (), (), cost, noise)
        for target, cost in zip(targets, costs)
    ]


class _Fold:
    """Partition only the sources that were visible on a prediction day."""

    def __init__(self, earlier, excluded):
        self.exclusions = Counter()
        self.samples = sum(len(row["samples"]) for row in earlier)
        self.training, self.vetoes = [], []
        _skip(
            self,
            "held_model_archive",
            sum(len(r["samples"]) for r in earlier if r["id"] in excluded),
        )

    def explain(self, prediction):
        require(
            len(self.training) + sum(self.exclusions.values()) == self.samples,
            "incomplete transfer coverage",
        )
        status = None
        if prediction["prior"] is None:
            if self.vetoes:
                status = "negative_veto"
            elif self.training:
                status = "unstable_fit"
            elif not self.samples:
                status = "no_earlier_samples"
            elif self.exclusions["held_model_archive"] == self.samples:
                status = "only_held_model"
            else:
                status = "no_compatible_prior"
        return dict(
            train_ids=self.training,
            blocked_by=self.vetoes,
            route=prediction["route"],
            abstention=status,
            earlier_samples=self.samples,
            exclusions=dict(self.exclusions),
        )


def holdout(root=ROOT, *, cross_model_only=False):
    """Forward-only replay. Score forecasts frozen before each experiment day."""
    end = report_day(None)
    rows = inventory(root, _archive_at=end)
    trials = []
    for r in rows:
        if r["category"] != "paired" or r["review_by"] < end.isoformat():
            continue
        earlier = [v for v in rows if known_before(v, r["date"])]
        for obs in r["samples"]:
            exclude = [r["id"]]
            if cross_model_only:
                # Exclusions carry every raw/content identity of the excluded
                # archive. A later import cannot retroactively mask an older row.
                exclude.extend(
                    v["id"]
                    for v in earlier
                    if any(s["target"]["model"] == obs["target"]["model"] for s in v["samples"])
                )
            fold = _Fold(earlier, set(exclude))
            prediction = _estimate(
                rows, obs["target"], r["date"], exclude, (), 0.0, 0.1, _fold=fold
            )
            errors = {
                k: abs(obs["gain"] - prediction[k])
                for k in ("prior", "default_gain", "nearest_gain")
                if prediction[k] is not None
            }
            trials.append(
                dict(
                    id=r["id"],
                    date=r["date"],
                    target=obs["target"],
                    **fold.explain(prediction),
                    errors=errors,
                    gain=obs["gain"],
                )
            )
    comparable = [v for v in trials if "prior" in v["errors"]]
    return dict(
        trials=trials,
        eligible=len(comparable),
        abstained=len(trials) - len(comparable),
        abstentions=dict(Counter(t["abstention"] for t in trials if t["abstention"])),
        routes=dict(Counter(t["route"] for t in trials)),
        target_models=len({t["target"]["model"] for t in trials}),
        cross_model_only=cross_model_only,
        mae={
            k: statistics.mean(t["errors"][k] for t in comparable)
            for k in ("default_gain", "nearest_gain", "prior")
        }
        if comparable
        else None,
        deployment_permitted=False,
    )


def compare(source, target, *, root=ROOT):
    """Retrospective matched replay, separate from the chronological score and planner."""
    data = {r["id"]: r for r in inventory(root) if r["category"] == "paired"}
    require(source in data and target in data and source != target, "need two reviewed archives")
    src, dst = data[source], data[target]
    source_ids = {k for s in src["samples"] for k in _identities(s)}
    require(
        src["date"] <= dst["date"]
        and all(_identities(s).isdisjoint(source_ids) for s in dst["samples"]),
        "reversed dates or overlapping evidence",
    )
    pairs = []
    for obs in dst["samples"]:
        require(
            any(s["target"] == obs["target"] for s in src["samples"]),
            "mismatched target or workload",
        )
        # Only the source and the candidate descriptors are visible at prediction time.
        score = _estimate([src], obs["target"], None, (), (), 0.0, 0.1)
        errors = {k: abs(obs["gain"] - score[k]) for k in ("prior", "default_gain", "nearest_gain")}
        pairs.append(
            dict(
                target=obs["target"], prediction=score["prior"], measured=obs["gain"], errors=errors
            )
        )
    return dict(
        scope="retrospective matched replay only",
        source=source,
        target=target,
        source_sha256=src["sha256"],
        target_sha256=dst["sha256"],
        pairs=pairs,
        mae={
            k: statistics.mean(p["errors"][k] for p in pairs)
            for k in ("default_gain", "nearest_gain", "prior")
        },
        deployment_permitted=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target", type=Path)
    group.add_argument("--holdout", action="store_true")
    group.add_argument("--cross-model-holdout", action="store_true")
    group.add_argument("--compare", nargs=2, metavar=("SOURCE_ID", "TARGET_ID"))
    parser.add_argument("--before")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--probe", action="append", default=[])
    parser.add_argument("--cost", type=float, default=0.0)
    parser.add_argument("--noise", type=float, default=0.10)
    args = parser.parse_args()
    if not args.target and (
        args.before or args.probe or args.exclude or args.cost or args.noise != 0.10
    ):
        parser.error("--before, --probe, --exclude, --cost and --noise require --target")
    if args.target:
        output = recommend(
            json.loads(args.target.read_text(encoding="utf-8-sig")),
            before=args.before,
            exclude=args.exclude,
            probes=args.probe,
            cost=args.cost,
            noise=args.noise,
        )
    elif args.compare:
        output = compare(*args.compare)
    elif args.holdout or args.cross_model_holdout:
        output = holdout(cross_model_only=args.cross_model_holdout)
    else:
        rows = [
            {k: v for k, v in r.items() if k not in ("comparison_rates", "pooled_fraction")}
            for r in inventory()
        ]
        output = dict(counts=dict(Counter(r["category"] for r in rows)), experiments=rows)
    print(json.dumps(output, allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
