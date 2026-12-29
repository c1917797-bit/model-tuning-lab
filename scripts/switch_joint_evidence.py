"""Paired, multi-length observations. Transport and activation belong to a trusted caller."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from statistics import median
import uuid

import switch_memory
import switch_space
from switch_capture import _batch
from switch_trial import digest, require
from switch_tuning import metrics, positive, sha

PROTOCOL = "joint-stream/v1"
KEYS = ("ttft_ms", "tpot_ms", "throughput_tps")


def identity(value):
    return bool(sha(value) and value != "0" * 64)


def validate_policy(case, profile, policy):
    loads = case["workloads"]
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
        and type(policy["cost"]) in (int, float)
        and math.isfinite(policy["cost"])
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
        require(
            not profile["synthetic"] and identity(policy["attestation_sha256"]),
            "service needs non-fixture profile and independent binding",
        )
    require(all(w["output_tokens"] >= 2 and w["batch"] <= 128 for w in loads), "unsupported cohort")


def memory_target(case, policy, profile, cfg):
    """The full mix, deployment class, layout and control define a single intervention."""
    model = case["model"]
    signature = digest(
        [
            PROTOCOL,
            case["hardware"],
            case["baseline"],
            case["workloads"],
            model["weight_index_sha256"],
            model["config_sha256"],
            policy["output_mode"],
            policy["references"],
            policy["runtime_sha256"],
            policy["scope"],
            policy["ttft_ratio"],
            policy["tpot_ratio"],
            policy["throughput_ratio"],
            profile["dominant"],
            case.get("traffic"),
        ]
    )
    # These three fields are index coordinates. The signature binds ALL rows and weights.
    keys = {
        k: max(w[k] for w in case["workloads"]) for k in ("input_tokens", "output_tokens", "batch")
    }
    return dict(
        model=model["name"],
        architecture=model["architecture"],
        soc=case["hardware"]["soc"],
        dtype=model["dtype"],
        framework=model["framework"],
        structure=model["structure"],
        workload="joint-" + policy["scope"] + "-" + signature,
        strategy="layout-" + digest(cfg),
        knob=1,
        tp=cfg["tp"],
        **keys,
    )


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


def verify(case, policy, request, receipt, seen):
    """Recompute all scores. Never accept a caller's aggregate in lieu of paired samples."""
    name = request["candidate"]
    require(
        receipt["protocol"] == PROTOCOL
        and receipt["request_sha256"] == digest(request)
        and receipt["scope"] == policy["scope"]
        and receipt["candidate"] == name,
        "unscheduled treatment or contract drift",
    )
    require(len(receipt["cells"]) == len(case["workloads"]), "missing or extra workload")
    summaries = []
    identity_rows = []
    reasons = set()
    for i, (w, cell) in enumerate(zip(case["workloads"], receipt["cells"])):
        check_reference(cell["reference"], w, policy["references"][i])
        require(
            cell["workload_sha256"] == digest(w) and len(cell["pairs"]) == policy["repeats"] + 1,
            "changed workload or insufficient rounds",
        )
        arms = {"control": [], name: []}
        first = None
        for j, pair in enumerate(cell["pairs"]):
            order = ["control", name]
            if j % 2:
                order.reverse()
            require([b["arm"] for b in pair] == order, "wrong paired order")
            for b in pair:
                arm = b["arm"]
                cfg = request["control"] if arm == "control" else request["treatment"]
                check_activation(b, b["sample_id"], cfg, policy["runtime_sha256"], seen)
                identity_rows.append([b["sample_id"], b["rank_proofs"]])
                require(b["released"] is True, "missing activation rollback")
                values, signature = metrics(b, w, cell["reference"])
                if first is None:
                    first = signature
                if values["quality"] != 1 or signature != first:
                    reasons.add("reference_or_length")
                if any(stop != "stop" for _, stop, _ in signature):
                    reasons.add("termination")
                if policy["output_mode"] == "exact" and any(
                    n != w["output_tokens"] for n, _, _ in signature
                ):
                    reasons.add("short_output")
                if j:
                    arms[arm].append(values)
        base, test = ({k: median(r[k] for r in arms[a]) for k in KEYS} for a in ("control", name))
        gain = test["throughput_tps"] / base["throughput_tps"] - 1
        margins = [
            policy["ttft_ratio"] - test["ttft_ms"] / base["ttft_ms"],
            policy["tpot_ratio"] - test["tpot_ms"] / base["tpot_ms"],
            1 + gain - policy["throughput_ratio"],
        ]
        require(all(math.isfinite(x) for x in margins) and gain > -1, "invalid ratios")
        summaries.append(dict(workload=w, control=base, treatment=test, gain=gain, margins=margins))
    margins = list(map(min, zip(*(r["margins"] for r in summaries))))
    gain = sum(r["gain"] * r["workload"]["weight"] for r in summaries) / sum(
        w["weight"] for w in case["workloads"]
    )
    return dict(
        candidate=name,
        # Identity prevents double-counting. Content also binds warmups and
        # non-median timings without pulling optional follow-up notes into the ID.
        evidence=digest(identity_rows),
        content_sha256=digest([PROTOCOL, receipt["request_sha256"], receipt["cells"]]),
        cells=summaries,
        gain=gain,
        margins=margins if not reasons else None,
        hard_failures=sorted(reasons),
        screening_pass=not reasons and min(margins) >= 0,
        deployment_permitted=False,
    )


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
):
    """One bounded step. Callbacks are Python objects, never imported from a report.
    activate(arm, config, sample_id) yields a mutable activation record. Its owner
    must set released=True on successful restoration. stream takes workload index
    before the ordinary switch_capture stream arguments.
    """
    case, policy, request, references = deepcopy((case, policy, request, references))
    import switch_joint_rank

    expected = switch_joint_rank.plan(
        case, switch_space.enumerate_space(case), profile, policy, history, root=root, before=before
    )["decision"]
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
        and 2 * (policy["repeats"] + 1) * sum(w["batch"] for w in case["workloads"])
        <= max_requests,
        "joint capture request budget",
    )
    require(len(references) == len(case["workloads"]), "reference set incomplete")
    for i, w in enumerate(case["workloads"]):
        check_reference(references[i], w, policy["references"][i])
    if policy["scope"] == "service":
        require(attempt_dir is not None, "service needs a persistent attempt directory")
        # Reserve before activation. A failed trial stays consumed, even without a receipt.
        path = Path(attempt_dir) / f"{digest(policy)}-{request['step']}.attempt"
        with path.open("x", encoding="ascii") as f:
            f.write(digest(request) + "\n")
    name = request["candidate"]
    cells = []
    seen = set()
    for i, w in enumerate(case["workloads"]):
        pairs = []
        for j in range(policy["repeats"] + 1):
            order = ["control", name]
            if j % 2:
                order.reverse()
            pair = []
            for arm in order:
                cfg = request["control"] if arm == "control" else request["treatment"]
                sid = digest(uuid.uuid4().hex)
                rows = None
                with activate(arm, deepcopy(cfg), sid) as proof:
                    check_activation(proof, sid, cfg, policy["runtime_sha256"], seen)
                    frozen = {
                        k: deepcopy(proof[k])
                        for k in ("sample_id", "rank_proofs", "activation", "runtime_sha256")
                    }
                    rows = _batch(lambda *args: stream(i, *args), sid, references[i], w, timeout_s)
                    require(
                        all(proof[k] == v for k, v in frozen.items()),
                        "activation changed during capture",
                    )
                require(rows and proof.get("released") is True, "missing activation rollback")
                values, signature = metrics(dict(requests=rows), w, references[i])
                require(
                    values["quality"] == 1 and all(s[1] == "stop" for s in signature),
                    "unsafe result, stop collection and retain failed attempt",
                )
                require(
                    policy["output_mode"] == "natural"
                    or all(s[0] == w["output_tokens"] for s in signature),
                    "output shorter than requested",
                )
                pair.append(dict(arm=arm, requests=rows, released=True, **frozen))
            pairs.append(pair)
        cells.append(dict(workload_sha256=digest(w), pairs=pairs, reference=references[i]))
    receipt = dict(
        scope=policy["scope"],
        protocol=PROTOCOL,
        request_sha256=digest(request),
        candidate=name,
        cells=cells,
    )
    verify(case, policy, request, receipt, set())
    return receipt


def proposal(case, policy, profile, request, row):
    """A proposal still needs an independent evidence check and ledger adoption."""
    validate_policy(case, profile, policy)
    require(
        policy["scope"] == "service" and row["candidate"] == request["candidate"],
        "offline or mismatched results cannot enter the registry",
    )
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
            name=PROTOCOL,
            case_sha256=digest(case),
            scope=policy["scope"],
            hardware=case["hardware"],
            config_sha256=case["model"]["config_sha256"],
            weight_index_sha256=case["model"]["weight_index_sha256"],
            runtime_sha256=policy["runtime_sha256"],
            references=policy["references"],
            output_mode=policy["output_mode"],
            dominant=profile["dominant"],
            traffic=case.get("traffic"),
            request_sha256=digest(request),
            control=case["baseline"],
            treatment=request["treatment"],
            profile_sha256=profile["evidence_sha256"],
            attestation_sha256=policy["attestation_sha256"],
            workloads=case["workloads"],
            repetitions=policy["repeats"],
            limits={k: policy[k] for k in ("ttft_ratio", "tpot_ratio", "throughput_ratio")},
        ),
        results=row,
        artifacts=["sha256:" + row["evidence"]],
        decision_reason="Await independent review of streams, process evidence and deployment scope.",
        next_loop="Reconstruct all arms from private receipts and check the full quality matrix.",
    )
    return switch_memory.attach(
        entry, target, gain=row["gain"], matched=not row["hard_failures"], evidence=row["evidence"]
    )
