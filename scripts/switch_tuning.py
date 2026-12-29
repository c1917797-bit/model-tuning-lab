"""Cross-layer experiment planning. Inputs are data, never shell commands or device leases."""

from __future__ import annotations

import math
import re
import statistics
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import switch_joint_contract as jc
import switch_memory
from switch_planner import net_lower_bound, search, transfer
from switch_probe import summarize
from switch_trial import digest, require

ROOT = Path(__file__).resolve().parents[1]
AXES = ("prefill_chunk", "gdn", "graph", "mtp")
METRICS = ("ttft_ms", "tpot_ms", "throughput_tps", "quality")


def _finite(x):
    # Avoid converting an unbounded JSON integer to float before validation.
    return type(x) in (float, int) and abs(x) <= sys.float_info.max


def positive(x):
    return _finite(x) and x > 0


def sha(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)


def bound_sha(s):
    return bool(sha(s) and s != "0" * 64)


def external_stream(case):
    soc = case["target"]["soc"]
    return (
        case["protocol"] == "paired-stream-v1"
        and isinstance(soc, str)
        and not soc.strip().casefold().startswith("cpu")
    )


def require_fixed_clock(*objects):
    for obj in objects:
        require(
            isinstance(obj, dict)
            and obj.get("traffic") is None
            and not {"arrival_ms", "arrivals_ms", "dispatch_ms", "cached_tokens"}.intersection(obj),
            "arrival evidence in fixed batch",
        )


def expand_grid(spec):
    """Enumerate a reviewed finite search space without silently truncating it."""
    case = dict(spec)
    require("candidates" not in case, "use either grid or explicit candidates")
    grid = case.pop("grid")
    require(set(grid) == set(AXES), "missing or extra grid axis")
    for axis, values in grid.items():
        require(
            isinstance(values, list)
            and 1 <= len(values) <= 17
            and all(type(v) is int for v in values)
            and len(values) == len(set(values)),
            "invalid grid axis",
        )
    require(math.prod(map(len, grid.values())) <= 17, "split large grids into reviewed cases")
    pool = {}
    for values in product(*(sorted(grid[a]) for a in AXES)):
        cfg = dict(zip(AXES, values))
        if cfg != case["baseline"]:
            pool["chunk%d_gdn%d_graph%d_mtp%d" % values] = cfg
    case["candidates"] = pool
    check_case(case)
    return case


def check_case(case):
    target, limits, baseline = case["target"], case["limits"], case["baseline"]
    require(case["protocol"] in ("cpu-reference-v1", "paired-stream-v1"), "unsupported protocol")
    require(
        all(
            type(target[x]) is int and target[x] > 0
            for x in ("batch", "tp", "input_tokens", "output_tokens")
        ),
        "invalid workload",
    )
    require(target["output_tokens"] >= 2 and target["batch"] <= 1024, "unmeasurable workload")
    require(
        all(
            isinstance(target[x], str) and target[x].strip()
            for x in ("model", "architecture", "framework", "soc", "dtype", "workload")
        ),
        "missing target",
    )
    require_fixed_clock(case, target)
    if external_stream(case):
        switch_memory.require_service_data(case)
    require(
        all(
            positive(limits[k])
            for k in ("ttft_ratio", "tpot_ratio", "throughput_ratio", "min_quality")
        ),
        "invalid objectives",
    )
    require(
        limits["min_quality"] <= 1 and type(case["allow_mtp"]) is bool, "invalid quality or policy"
    )
    require(3 <= case["repeats"] <= 100 and type(case["repeats"]) is int, "need paired repetitions")
    pool = case["candidates"]
    require(
        type(case["budget"]) is int and 1 <= case["budget"] <= len(pool) <= 16, "invalid budget"
    )
    require(
        all(sha(case[k]) and case[k] != "0" * 64 for k in ("dataset_sha256", "runtime_sha256")),
        "unbound data or runtime",
    )
    require(positive(case.get("noise", 0.1)), "invalid measurement uncertainty")
    costs = case.get("transfer_cost", {})
    require(
        isinstance(costs, dict)
        and set(costs) <= set(pool)
        and all(_finite(v) and v >= 0 for v in costs.values()),
        "invalid migration cost",
    )
    sizes = case.get("decode_graph_sizes")
    if sizes is not None:
        # Width in active request slots. Runtime-specific token/slot mapping
        # (especially with MTP) must be verified by the activation callback.
        require(
            case["protocol"] == "paired-stream-v1"
            and isinstance(sizes, list)
            and sizes
            and all(type(n) is int and max(2, target["batch"]) <= n <= 65536 for n in sizes)
            and len(sizes) == len(set(sizes)),
            "invalid decode graph sizes",
        )
    seen = set()
    for name, cfg in [("control", baseline), *pool.items()]:
        require(
            name != ""
            and re.fullmatch("[a-z][a-z0-9_-]{0,62}", name)
            and set(cfg) == set(AXES)
            and all(type(v) is int for v in cfg.values()),
            "invalid candidate",
        )
        require(
            cfg["gdn"] in (0, 1)
            and cfg["graph"] in ([0, *sizes] if sizes else (0, 1))
            and cfg["mtp"] in range(5)
            and 0 < cfg["prefill_chunk"] <= target["input_tokens"],
            "invalid strategy",
        )
        require(not cfg["mtp"] or case["allow_mtp"], "MTP not permitted")
        require(digest(cfg) not in seen, "duplicate treatment")
        seen.add(digest(cfg))
    require("control" not in pool, "reserved control name")
    require(not baseline["mtp"], "use an independent autoregressive reference")


def features(target, cfg):
    """Interactions give a product kernel when embedded in the planner's RBF."""
    q = math.log2(target["input_tokens"]) / 12
    d = math.log2(target["output_tokens"]) / 10
    b = math.log2(target["batch"]) / 5
    chunk = math.log2(cfg["prefill_chunk"]) / 6
    g, graph, draft = cfg["gdn"], int(bool(cfg["graph"])), cfg["mtp"] / 2
    padding = math.log2(cfg["graph"] / target["batch"]) if cfg["graph"] > 1 else 0
    structure = target.get("structure")
    linear = structure["linear_layers"] / structure["num_hidden_layers"] if structure else 0
    hidden = math.log2(structure["hidden_size"]) / 12 if structure else 0
    return [
        q,
        d,
        b,
        math.log2(target["tp"]) / 3,
        chunk,
        g,
        graph,
        draft,
        q * chunk,
        b * chunk,
        b * g,
        g * graph,
        d * graph,
        draft * graph,
        b * draft,
        padding,
        padding * draft,
        linear * g,
        hidden * chunk,
    ]


def strategy(case, name):
    cfg = case["candidates"][name]
    target = dict(case["target"])
    scope = digest(
        [case[k] for k in ("protocol", "dataset_sha256", "baseline", "limits", "runtime_sha256")]
    )
    target["workload"] += ":" + scope
    changes = [k for k in AXES if cfg[k] != case["baseline"][k]]
    if len(changes) == 1 and cfg[changes[0]] > 0:
        return dict(target, strategy=changes[0], knob=cfg[changes[0]])
    # Joint treatments have their own identity. Do not assign their wins to an ingredient.
    return dict(target, strategy="bundle_" + digest(cfg)[:16], knob=1)


def stream_metrics(rows, target, reference):
    """Request-level gates and latencies. Only the clock owner can compute throughput."""
    require(
        isinstance(rows, list) and len(rows) == len(reference) == target["batch"],
        "incomplete batch",
    )
    samples, identity = [], []
    for row, expected in zip(rows, reference):
        require(
            type(expected["id"]) in (str, int)
            and type(row["id"]) is type(expected["id"])
            and row["id"] == expected["id"]
            and row["prompt_sha256"] == expected["prompt_sha256"]
            and bound_sha(expected["prompt_sha256"])
            and bound_sha(expected["answer_sha256"])
            and sha(row["answer_sha256"]),
            "request or reference mismatch",
        )
        require(row["finish"] in ("stop", "fixed", "length", "error"), "unknown termination")
        first, last, end = [row[k] for k in ("first_ms", "last_ms", "end_ms")]
        n = row["tokens"]
        require(
            all(positive(v) for v in (first, last, end))
            and first < last <= end
            and type(n) is int
            and 2 <= n <= target["output_tokens"]
            and type(row["input_tokens"]) is int
            and row["input_tokens"] == target["input_tokens"],
            "invalid token timing, length or truncation",
        )
        samples.append(
            dict(
                ttft_ms=first,
                tpot_ms=(last - first) / (n - 1),
                e2e_ms=end,
                completion_tokens=n,
                correct=row["answer_sha256"] == expected["answer_sha256"],
            )
        )
        identity.append((n, row["finish"], row["answer_sha256"]))
    require(len({x["id"] for x in rows}) == target["batch"], "duplicate request")
    data = summarize(samples)
    del data["throughput_tps"]  # summarize also serves the serial canary.
    return data, identity


def metrics(batch, target, reference):
    """Fixed batch. Shared dispatch time; aggregate tokens divided by makespan."""
    rows = batch["requests"]
    require(isinstance(rows, list), "incomplete batch")
    require_fixed_clock(batch, target, *rows)
    data, identity = stream_metrics(rows, target, reference)
    data["throughput_tps"] = 1000 * sum(x["tokens"] for x in rows) / max(x["end_ms"] for x in rows)
    return data, identity


def evaluate(case, name, receipt):
    """One intervention, immutable scope, two arms, alternating order and reference-backed checks."""
    check_case(case)
    require_fixed_clock(receipt)
    if external_stream(case):
        switch_memory.require_service_data(receipt)
    require(
        name in case["candidates"]
        and receipt["candidate"] == name
        and receipt["case_sha256"] == digest(case),
        "wrong experiment",
    )
    reference = receipt["reference"]
    require(digest(reference) == case["dataset_sha256"], "reference drift")
    rounds = receipt["rounds"]
    require(len(rounds) == case["repeats"] + 1, "incomplete pairs")
    arms = {"control": [], name: []}
    limits, first_id = case["limits"], None
    reasons = set()
    ids = set()
    for idx, pair in enumerate(rounds):
        order = ["control", name] if idx % 2 == 0 else [name, "control"]
        require([b["arm"] for b in pair] == order, "wrong pairing order")
        for b in pair:
            require(
                sha(b["sample_id"]) and b["sample_id"] != "0" * 64 and b["sample_id"] not in ids,
                "repeated sample",
            )
            ids.add(b["sample_id"])
            arm = b["arm"]
            cfg = case["baseline"] if arm == "control" else case["candidates"][arm]
            require(
                b["settings_sha256"] == digest(cfg)
                and b["runtime_sha256"] == case["runtime_sha256"]
                and digest(b["activation"]) == digest(cfg),
                "configuration or path drift",
            )
            values, signature = metrics(b, case["target"], reference)
            if first_id is None:
                first_id = signature
            stop = "fixed" if case["protocol"] == "cpu-reference-v1" else "stop"
            if not all(row[1] == stop for row in signature):
                reasons.add("termination")
            if signature != first_id:
                reasons.add("output_or_length")
            if values["quality"] < limits["min_quality"] or any(
                answer == "0" * 64 for _, _, answer in signature
            ):
                reasons.add("quality")
            if idx:
                arms[arm].append(values)

    def summary(a):
        return {key: statistics.median(v[key] for v in arms[a]) for key in METRICS}

    base, test = summary("control"), summary(name)
    gain = test["throughput_tps"] / base["throughput_tps"] - 1
    margins = [
        limits["ttft_ratio"] - test["ttft_ms"] / base["ttft_ms"],
        limits["tpot_ratio"] - test["tpot_ms"] / base["tpot_ms"],
        1 + gain - limits["throughput_ratio"],
        test["quality"] - limits["min_quality"],
    ]
    require(all(math.isfinite(x) for x in margins), "invalid margins")
    return dict(
        candidate=name,
        case_sha256=digest(case),
        evidence=digest(receipt),
        control=base,
        treatment=test,
        gain=gain,
        margins=margins if not reasons else None,
        hard_failures=sorted(reasons),
        screening_pass=not reasons and min(margins) >= 0,
        training_scope=case["protocol"],
        deployment_permitted=False,
    )


def calibrate(row, memory, noise, cost):
    """Conjugate normal update on one disjoint, reference-checked target comparison."""
    if row["hard_failures"]:
        return dict(route="avoid", reason="failed output gate")
    sources = [s["id"] for s in memory["evidence"]]
    if memory["route"] == "avoid":
        return dict(route="avoid", reason="held by reviewed prior", sources=sources)

    def abstain(reason):
        return dict(
            route="review",
            reason=reason,
            sources=sources,
            prior=None,
            posterior=None,
            sd=None,
            net_lower=None,
        )

    known = memory["posterior"] is not None
    if "unstable transfer fit" in memory.get("reasons", ()) or (
        not known and (sources or memory.get("sd") is not None or memory["route"] == "probe")
    ):
        return abstain("unstable transfer fit")
    mean, scale = (memory["posterior"], memory.get("sd")) if known else (0.0, 1.0)
    if not _finite(mean) or not positive(scale):
        return abstain("unstable transfer fit")
    require(positive(noise) and _finite(cost) and cost >= 0, "invalid noise or cost")
    if not _finite(row["gain"]):
        return abstain("invalid target gain")
    # Unit-normal coefficient with feature scale gives the desired prior variance.
    # Solve the observation term with the same precision guards as historical
    # transfer. Add the prior contribution separately to avoid centering a small
    # observation around a large mean, and charge cost only on the final bound.
    try:
        fit = transfer([], [scale], [float(row["gain"])], float(noise), 0.0)
    except ArithmeticError:
        return abstain("unstable target update")
    sd = fit["sd"]
    ratio = scale / noise
    prior_term = mean / (1 + ratio * ratio)
    updated = prior_term + fit["posterior"]
    lower = net_lower_bound(updated, sd, cost, prior_term, fit["posterior"])
    if not positive(sd) or not _finite(updated) or not _finite(lower):
        return abstain("unstable target update")
    # Keep the verified floating-point score for Bayesian updates. Use the
    # same strict comparison as historical vetoes for verified service pairs.
    paired = row.get("training_scope") == "paired-stream-v1"
    clears_cost = (
        jc.comparison_gain(jc.gain_basis(row, paired_stream=paired)) > Fraction(str(cost))
        if paired or "cells" in row
        else row["gain"] > cost
    )
    allow = row["screening_pass"] and clears_cost and lower > 0
    return dict(
        prior=mean if known else None,
        posterior=updated,
        sd=sd,
        net_lower=lower,
        route="review_candidate" if allow else "review",
        sources=sources,
    )


def plan(case, receipts, *, root=ROOT, before=None):
    """Rebuild the history for every decision. No bare GP labels or unverified cache accepted."""
    check_case(case)
    require(len(receipts) <= case["budget"], "experiment budget exceeded")
    seen, seen_ids, held = {}, set(), {}
    names = sorted(case["candidates"])
    costs = case.get("transfer_cost", {})
    snapshot = switch_memory.recommend_many(
        [strategy(case, n) for n in names],
        root=root,
        before=before,
        costs=[costs.get(n, 0.0) for n in names],
        noise=case.get("noise", 0.1),
    )
    memory = dict(zip(names, snapshot))
    active_ids = set()
    # Do not train on the target receipt twice after an operator registers it.
    historical = {r["evidence"] for item in snapshot for r in item["evidence"]}
    historical.update(r.get("canonical_sha256") for item in snapshot for r in item["evidence"])
    for rec in receipts:
        name = rec["candidate"]
        if case["protocol"] == "paired-stream-v1":
            from switch_capture import verify_capture

            row = verify_capture(case, name, rec)
        else:
            row = evaluate(case, name, rec)
        for pair in rec["rounds"]:
            for batch in pair:
                for key in ("sample_id", "proof_sha256"):
                    if key in batch:
                        token = batch[key]
                        require(token not in active_ids, "reused activation or sample")
                        active_ids.add(token)
        require(row["evidence"] not in historical, "receipt already in historical prior")
        require(name not in seen and row["evidence"] not in seen_ids, "repeated treatment")
        if memory[name]["route"] == "avoid":
            # Keep failures for quality review, never train the GP on a held retry.
            require(row["hard_failures"], "receipt for a held treatment")
            held[name] = memory[name]
        row["calibration"] = calibrate(
            row, memory[name], case.get("noise", 0.1), costs.get(name, 0)
        )
        seen[name] = row
        seen_ids.add(row["evidence"])
    remaining = case["budget"] - len(seen)
    common = dict(
        case_sha256=digest(case),
        observations=list(seen.values()),
        remaining=remaining,
        deployment_permitted=False,
        device_requested=False,
        held=held,
    )
    if any(v["hard_failures"] for v in seen.values()):
        return dict(**common, next_action="quality_review", ranking=[])
    if remaining == 0:
        return dict(**common, next_action="budget_review", ranking=[])
    pool = []
    for name in sorted(set(names) - set(seen)):
        recommendation = memory[name]
        if recommendation["route"] == "avoid":
            held[name] = recommendation
        else:
            pool.append(name)
    if not pool:
        return dict(**common, next_action="review", ranking=[])

    def vector(key):
        return features(case["target"], case["candidates"][key])

    ranking = []
    if len(seen) >= 2 and len(pool) >= 2:
        # A constant, exact quality match has no variation to learn. Treat it as
        # a hard gate, not a zero-margin Gaussian with 50% failure probability.
        outcomes = [v["margins"] for v in seen.values()]
        dims = 3 if len({v[-1] for v in outcomes}) == 1 else 4
        ranked = search(
            [vector(k) for k in seen], [v[:dims] for v in outcomes], [vector(k) for k in pool]
        )
        for r in ranked:
            name = pool[r.pop("index")]
            ranking.append(
                dict(candidate=name, **r, memory=memory[name], learned_metrics=list(METRICS[:dims]))
            )

        # Keep well-separated probabilities primary. Use the reviewed lower bound for near ties.
        def score(item):
            prior = item["memory"]
            utility = (
                prior["net_lower"]
                if prior["route"] == "probe"
                else -costs.get(item["candidate"], 0)
            )
            value = item["two" if remaining >= 2 else "one"]
            return round(value, 2), utility, value, item["one"]

        ranking.sort(key=score, reverse=True)
        mode = "two_step" if remaining >= 2 else "one_step"
    else:

        def seed(k):
            prior = memory[k]
            # In cold start prefer a supported positive strategy, otherwise an isolated change.
            return (
                prior["net_lower"] if prior["route"] == "probe" else -costs.get(k, 0),
                -sum(case["candidates"][k][axis] != case["baseline"][axis] for axis in AXES),
            )

        ranking = [
            dict(candidate=k, memory=memory[k]) for k in sorted(pool, key=seed, reverse=True)
        ]
        mode = "cold_start" if len(seen) < 2 else "only_candidate"
    return dict(
        **common,
        next_action="screen",
        method=mode,
        ranking=ranking,
        selected=ranking[0]["candidate"],
    )


def queue_bound(arrivals_ms, width, max_wait_ms):
    """FIFO partial-batch dispatch timeout. Lower bound on TTFT from waiting alone."""
    require(
        isinstance(arrivals_ms, list)
        and arrivals_ms
        and type(width) is int
        and width > 0
        and type(max_wait_ms) in (float, int)
        and math.isfinite(max_wait_ms)
        and max_wait_ms >= 0
        and all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in arrivals_ms)
        and sorted(arrivals_ms) == arrivals_ms,
        "invalid arrival trace",
    )
    times, groups = [], []
    i = 0
    while i < len(arrivals_ms):
        timeout = arrivals_ms[i] + max_wait_ms
        j = i + 1
        while j < len(arrivals_ms) and j - i < width and arrivals_ms[j] <= timeout:
            j += 1
        dispatch = arrivals_ms[j - 1] if j - i == width else timeout
        times.extend(dispatch - t for t in arrivals_ms[i:j])
        groups.append(j - i)
        i = j
    return dict(
        sizes=groups,
        p95_wait_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
        scope="queue only, excludes engine service time",
    )
