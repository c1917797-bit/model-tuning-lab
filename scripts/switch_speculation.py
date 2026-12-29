"""Offline MTP admission and matched decode hypotheses. No imports from a serving runtime."""

from collections import Counter
from datetime import date
from fractions import Fraction
import math
import re
import unicodedata

from switch_trial import digest, require

SCHEMA = "switch-speculation/v1"


def _sha(value):
    return isinstance(value, str) and value != "0" * 64 and re.fullmatch("[0-9a-f]{64}", value)


def _int(value, low=1, high=2**31 - 1):
    return type(value) is int and low <= value <= high


def _fields(obj, fields):
    require(isinstance(obj, dict) and set(obj) == set(fields.split()), "speculation fields")


def _day(stamp):
    require(isinstance(stamp, str), "invalid speculation date")
    day = date.fromisoformat(stamp)
    require(day.isoformat() == stamp, "invalid speculation date")
    return day


def target_sha256(case):
    """The runtime capability belongs to this model, hardware and checkpoint identity."""
    return digest([case["model"], case["hardware"], case.get("checkpoints")])


def context_sha256(case):
    """Bind the entire offered mix, even when looking at one workload in that mix."""
    spec = case["speculation"]
    return digest(
        [
            SCHEMA,
            target_sha256(case),
            spec["capability"],
            spec["runtime_sha256"],
            spec["output_mode"],
            spec["references"],
            case["workloads"],
            case.get("traffic"),
            case.get("batch_timeout_ms", 0),
        ]
    )


def _claim(seen, token):
    require(_sha(token) and token not in seen, "missing or reused speculation evidence")
    seen.add(token)


def _review(packet, cutoff, seen):
    _fields(packet, "payload review")
    data, review = packet["payload"], packet["review"]
    _fields(review, "author reviewer state reviewed_on payload_sha256 review_sha256")
    day = _day(review["reviewed_on"])
    names = [review[k] for k in ("author", "reviewer")]
    require(
        isinstance(data, dict)
        and review["state"] == "adopted"
        and all(isinstance(s, str) and s.isprintable() and 0 < len(s.strip()) <= 128 for s in names)
        and len({unicodedata.normalize("NFKC", s).strip().casefold() for s in names}) == 2
        and day < cutoff
        and review["payload_sha256"] == digest(data)
        and review["review_sha256"]
        == digest({k: v for k, v in review.items() if k != "review_sha256"}),
        "unreviewed, changed or late speculation evidence",
    )
    _claim(seen, data.get("evidence_sha256"))
    _claim(seen, review["payload_sha256"])
    _claim(seen, review["review_sha256"])
    return data, day


def _layers(case):
    return case["model"]["structure"]["mtp_layers"]


def max_steps(case):
    """After validate(), this is a constant-time feasibility lookup."""
    if "speculation" not in case:
        return _layers(case)
    return case["speculation"]["capability"]["payload"]["max_draft_steps"]


def workspace_bytes(case, cfg):
    """Additional per-rank scratch only. Resident layers and KV/state are budgeted separately."""
    if "speculation" not in case or not cfg["mtp"]:
        return 0
    cap = case["speculation"]["capability"]["payload"]
    return cfg["max_num_seqs"] * cfg["mtp"] * cap["workspace_bytes_per_slot"]


def _run(run, steps, width, limit, exact):
    _fields(run, "sample_sha256 histogram native_step_ns draft_round_ns verify_round_ns")
    times = [run[k] for k in ("native_step_ns", "draft_round_ns", "verify_round_ns")]
    require(all(_int(t, 1, 2**63 - 1) for t in times), "missing speculation cost")
    histogram = run["histogram"]
    require(isinstance(histogram, list) and 1 <= len(histogram) <= 65536, "invalid histogram")
    balance, bins = Counter(), set()
    rounds = tokens = proposals = accepted = 0
    for row in histogram:
        _fields(row, "remaining proposed accepted rounds")
        r, p, a, n = (row[k] for k in ("remaining", "proposed", "accepted", "rounds"))
        require(
            _int(r, 1, limit)
            and _int(p, 0, steps)
            and _int(a, 0, min(p, r))
            and _int(n, 1, width)
            and (r, p, a) not in bins,
            "invalid proposal or accepted prefix histogram",
        )
        bins.add((r, p, a))
        # A correct prefix may be followed by one verified token. At the end
        # of a sequence there may be no room for that extra token.
        emitted = min(r, a + 1)
        balance[r] += n
        balance[r - emitted] -= n
        rounds += n
        tokens += emitted * n
        proposals += p * n
        accepted += a * n
    # A visit to r consumes one previous transition or starts a request.
    # Strictly decreasing r makes these balances sufficient for complete paths.
    require(
        balance.pop(0, 0) == -width
        and all(v >= 0 for v in balance.values())
        and (not exact or balance[limit] == width)
        and proposals > 0,
        "incomplete or inconsistent speculation paths",
    )
    native, draft, verify = times
    relative = (draft + verify) / native
    effective = tokens / rounds
    ratio = Fraction(tokens * native, rounds * max(native, draft + verify))
    return dict(
        rounds=rounds,
        proposals=proposals,
        accepted=accepted,
        tokens=tokens,
        effective_tokens=effective,
        relative_cost=relative,
        # No bonus for assuming a verification is cheaper than a native step.
        net_gain=float(ratio - 1),
        speed_ratio=[ratio.numerator, ratio.denominator],
    )


def _runs(case, data, i):
    work = case["workloads"][i]
    width = case["traffic"][i]["concurrency"] if case.get("traffic") is not None else work["batch"]
    limit = work["output_tokens"] - 1  # The first token is already produced by Prefill.
    require(_int(width) and _int(limit), "no measurable speculative decode")
    exact = case["speculation"]["output_mode"] == "exact"
    return [_run(r, data["settings"]["mtp"], width, limit, exact) for r in data["runs"]]


def _settings(case, cfg, steps):
    # Match the axis domains without recursively enumerating the space.
    # Feasibility (including memory and topology) remains the planner's gate.
    flags = {"graph", "gdn", "prefix_cache"}
    return (
        isinstance(cfg, dict)
        and set(cfg) - {"operator_sha256"} == set(case["baseline"])
        and all(_int(cfg[k], 0, 1) if k in flags else _int(cfg[k]) for k in case["baseline"])
        and ("operator_sha256" not in cfg or _sha(cfg["operator_sha256"]))
        and cfg["pp"] == 1
        and cfg["mtp"] <= steps
    )


def validate(case, *, before=None, policy=None):
    """Check once before enumerating layouts. No speculative service protocol is enabled."""
    if "speculation" not in case:
        return
    require(
        (policy is None or policy.get("scope") == "offline") and case.get("scope") != "service",
        "speculation is offline only",
    )
    spec = case["speculation"]
    _fields(spec, "schema before runtime_sha256 output_mode references capability history")
    if policy is not None:
        require(
            all(policy.get(k) == spec[k] for k in ("runtime_sha256", "references", "output_mode")),
            "inconsistent speculation policy",
        )
    cutoff = _day(spec["before"])
    require(
        cutoff <= date.today() and (before is None or cutoff <= _day(before)),
        "future speculation cutoff",
    )
    refs, loads = spec["references"], case["workloads"]
    require(
        isinstance(loads, list)
        and 1 <= len(loads) <= 256
        and all(
            type(w.get("weight")) in (float, int)
            and 0 < w["weight"] <= 2**31
            and _int(w.get("output_tokens"))
            and _int(w.get("batch"))
            for w in loads
        ),
        "invalid speculation workloads",
    )
    seen = {digest(["unbound", w]) for w in loads}
    seen.add(digest(["unbound", case["hardware"]]))
    require(
        spec["schema"] == SCHEMA
        and spec["output_mode"] in ("natural", "exact")
        and isinstance(refs, list)
        and len(refs) == len(loads)
        and all(_sha(case["model"].get(k)) for k in ("config_sha256", "weight_index_sha256")),
        "invalid speculation context",
    )
    for pin in [spec["runtime_sha256"], *refs]:
        _claim(seen, pin)
    cap, authorized = _review(spec["capability"], cutoff, seen)
    _fields(
        cap,
        "target_sha256 physical_layers max_draft_steps layer_reuse workspace_bytes_per_slot "
        "runtime_sha256 evidence_sha256",
    )
    steps = cap["max_draft_steps"]
    layers = _layers(case)
    require(
        cap["target_sha256"] == target_sha256(case)
        and cap["runtime_sha256"] == spec["runtime_sha256"]
        and _int(layers, 0)
        and _int(cap["physical_layers"], 0)
        and cap["physical_layers"] == layers
        and _int(steps, 0, 32)
        and type(cap["layer_reuse"]) is bool
        and (layers > 0 or (steps == 0 and not cap["layer_reuse"]))
        and (steps <= layers or cap["layer_reuse"])
        and _int(cap["workspace_bytes_per_slot"], int(steps > 0), 2**40),
        "invalid MTP runtime capability",
    )
    context = context_sha256(case)
    indices = {digest(w): i for i, w in enumerate(loads)}
    history = spec["history"]
    require(
        len(indices) == len(loads) and isinstance(history, list) and len(history) <= 1024,
        "invalid speculation history",
    )
    bins = 0
    for packet in history:
        data, reviewed = _review(packet, cutoff, seen)
        _fields(
            data,
            "context_sha256 settings workload_sha256 measured_on quality_pass evidence_sha256 runs",
        )
        cfg = data["settings"]
        runs = data["runs"]
        require(
            authorized <= _day(data["measured_on"]) <= reviewed
            and data["context_sha256"] == context
            and _sha(data["workload_sha256"])
            and data["workload_sha256"] in indices
            and data["quality_pass"] is True
            and _settings(case, cfg, steps)
            and isinstance(runs, list)
            and 3 <= len(runs) <= 10,
            "unmatched or invalid speculation observation",
        )
        for run in runs:
            require(isinstance(run, dict) and isinstance(run.get("histogram"), list), "missing run")
            _claim(seen, run.get("sample_sha256"))
            bins += len(run["histogram"])
            require(bins <= 262144, "speculation histogram budget")
        _runs(case, data, indices[data["workload_sha256"]])


def evidence_ids(case):
    """Identifiers that must stay disjoint from subsequent trials."""
    if "speculation" not in case:
        return set()
    spec = case["speculation"]
    result = set()
    for packet in [spec["capability"], *spec["history"]]:
        result.add(packet["payload"]["evidence_sha256"])
        result.add(packet["review"]["payload_sha256"])
        result.add(packet["review"]["review_sha256"])
        result.update(r["sample_sha256"] for r in packet["payload"].get("runs", []))
    return result


def signals(case, cfg):
    """Planning-only features for one exact layout in a previously validated case."""
    steps = cfg["mtp"]
    require(_int(steps, 0, max_steps(case)), "unsupported draft depth")
    result = dict(
        known=False,
        physical_layers=_layers(case),
        steps=steps,
        workspace_bytes=workspace_bytes(case, cfg),
        effective_tokens=1.0,
        net_gain=0.0,
        coverage=0.0,
        cells=[],
    )
    if not steps or "speculation" not in case:
        return result
    loads = case["workloads"]
    weights = math.fsum(w["weight"] for w in loads)
    rows = {digest(w): [] for w in loads}
    key = digest(cfg)
    for packet in case["speculation"]["history"]:
        data = packet["payload"]
        if digest(data["settings"]) == key:
            rows[data["workload_sha256"]].append(data)
    cells = result["cells"]
    for i, w in enumerate(loads):
        workload = digest(w)
        matches = rows[workload]
        runs = [r for data in matches for r in _runs(case, data, i)]
        cells.append(
            dict(
                workload_sha256=workload,
                known=bool(runs),
                weight=w["weight"] / weights,
                evidence=[data["evidence_sha256"] for data in matches],
                runs=runs,
                effective_tokens=min((r["effective_tokens"] for r in runs), default=1.0),
                net_gain=min((r["net_gain"] for r in runs), default=0.0),
            )
        )
    result.update(
        known=all(c["known"] for c in cells),
        coverage=math.fsum(w["weight"] for w, c in zip(loads, cells) if c["known"]) / weights,
        effective_tokens=math.fsum(c["weight"] * c["effective_tokens"] for c in cells),
        # A missing class has zero credit. A slow class remains visible.
        net_gain=min(c["net_gain"] for c in cells),
    )
    return result


def compare(case, cfg, current, control):
    """Compare MTP effects within each workload, before taking the weakest contrast.

    Effects are normalized to each layout with its own drafter off. Repeats
    across two packets are not necessarily paired, even at the same index.
    """

    def interval(signal, i):
        if not signal["steps"]:
            return (Fraction(1), Fraction(1))
        runs = signal["cells"][i]["runs"]
        if not runs:
            return None
        speeds = [Fraction(*r["speed_ratio"]) for r in runs]
        return min(speeds), max(speeds)

    cells = []
    for i, workload in enumerate(case["workloads"]):
        left, right = interval(current, i), interval(control, i)
        known = left is not None and right is not None
        # A negative observation remains useful even when its counterpart
        # is unknown. Incomplete evidence must not earn positive credit.
        a = left[0] if left else Fraction(1)
        b = right[1] if right else Fraction(1)
        if cfg == case["baseline"]:
            a = b
        if not known:
            a = min(a, b)
        cells.append(
            dict(
                workload_sha256=digest(workload),
                known=known,
                contrast=float((a - b) / max(a, b)),
            )
        )
    worst = min(cells, key=lambda row: row["contrast"])
    return dict(
        cells=cells,
        complete=all(c["known"] for c in cells),
        score=worst["contrast"],
        limiting_workload=worst["workload_sha256"],
    )
