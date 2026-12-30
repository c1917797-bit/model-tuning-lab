"""Audit nearest-rank first-token tails across measured rounds and frozen FIFO cohorts."""

from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
import math

from switch_trial import digest, require

ARMS = ("control", "treatment")
PROFILE = "switch-arrival-profile/v1"
PHASES = ("prefill_only_ms", "mixed_ms", "other_decode_only_ms", "unclassified_ms")


def check_mode(case, policy):
    require(
        "arrival_path" not in case and "arrival_path" not in policy,
        "separate arrival profile required",
    )
    if "arrival_steps" in case:
        import switch_arrival_steps as steps

        require(
            case["arrival_steps"] == steps.SCHEMA
            and policy["scope"] == "offline"
            and case.get("traffic") is not None
            and not {
                "hypic_replay",
                "rewrite_profile_sha256",
                "rewrite_reserves_sha256",
            }.intersection(case),
            "arrival step tracing needs a separate offline traffic case",
        )


def order_pin(batch, request_sha256, workload_sha256, j, protocol):
    return digest(
        [
            "switch-arrival-order/v1",
            protocol,
            request_sha256,
            workload_sha256,
            j,
            {k: v for k, v in batch.items() if k != "arrival_order_sha256"},
        ]
    )


def windows(case, cfg, batch, proof=None, *, profiling=False):
    """Freeze caller-supplied synchronized rank events only after activation release."""
    source = proof if proof is not None else batch
    require(("arrival_path" in source) == profiling, "missing or unexpected arrival path")
    if profiling:
        require("arrival_steps" in case, "arrival profile requires step clocks")
        if proof is not None:
            batch["arrival_path"] = deepcopy(proof["arrival_path"])
        doc = batch["arrival_path"]
        require(
            type(doc) is dict and doc.get("sample_id") == batch["sample_id"],
            "different profile activation",
        )
    if "arrival_steps" not in case:
        require("arrival_steps" not in source, "unexpected arrival steps")
        return None
    import switch_arrival_steps as steps

    if proof is not None:
        require(
            all(
                proof[k] == batch[k]
                for k in ("activation", "runtime_sha256", "rank_proofs", "sample_id")
            ),
            "activation changed at release",
        )
        data = deepcopy(proof.get("arrival_steps"))
        require(
            isinstance(data, dict) and {"schema", "ranks"} <= data.keys(), "missing arrival steps"
        )
        batch["arrival_steps"] = data
        if "trace_sha256" not in data:
            data["trace_sha256"] = steps.seal(batch)
    return steps.verify(case, cfg, batch)


def _clock(changes):
    """Prefix integrals of the union and the singly covered part of decode windows."""
    times = sorted(changes)
    union, single, active = [], [], []
    count = covered = alone = last = 0
    for at in times:
        covered += (at - last) * (count > 0)
        alone += (at - last) * (count == 1)
        count += changes[at]
        union.append(covered)
        single.append(alone)
        active.append(count)
        last = at

    def before(at, *, exclusive=False):
        i = bisect_right(times, at) - 1
        if i < 0:
            return 0
        if exclusive:
            return single[i] + (at - times[i]) * (active[i] == 1)
        return union[i] + (at - times[i]) * (active[i] > 0)

    return before


def _exposure(row, parts, before):
    # All windows are unions within a request. Its own decode may start
    # before the client observes token one, but never inside its own prefill.
    start = round(row["dispatch_ms"] * 1e6)
    end = round((row["arrival_ms"] + row["first_ms"]) * 1e6)
    other = before(end) - before(start)
    for a, b in parts["decode"]:
        if a >= end:
            break
        other -= before(min(end, b), exclusive=True) - before(a, exclusive=True)
    own = sum(b - a for a, b in parts["prefill"])
    mixed = sum(before(b) - before(a) for a, b in parts["prefill"])
    buckets = [own - mixed, mixed, other - mixed, end - start - own - other + mixed]
    require(min(buckets) >= 0, "overlapping arrival accounting")
    return [v / 1e6 for v in buckets]


def layout(case):
    jobs = sorted(
        (at, i, j)
        for i, plan in enumerate(case["traffic"])
        for j, at in enumerate(plan["arrivals_ms"])
    )
    return [(i, j) for _, i, j in jobs]


def collect(groups, jobs, width, requests, arm, parts, repeats):
    """Keep enough upper order statistics to reconstruct all three levels of P95."""
    clocks = {}
    if parts is not None:
        changes = defaultdict(Counter)
        for part in parts:
            events = changes[part["replica"]]
            for a, b in part["decode"]:
                events[a] += 1
                events[b] -= 1
        clocks = {k: _clock(v) for k, v in changes.items()}
    bins = defaultdict(list)
    ordered = []
    for pos, (i, j) in enumerate(jobs):
        r = requests[i][j]
        first = r["first_ms"]
        point = [first, min(first, r["dispatch_ms"] - r["arrival_ms"])]
        if parts is not None:
            part = parts[pos]
            point.extend(_exposure(r, part, clocks[part["replica"]]))
        bins[pos // width, i].append(point)
        ordered.append(point)
    for (band, i), points in bins.items():
        group = groups.setdefault(
            (band, i), dict(band=band, workload=i, count=len(points), control=[], treatment=[])
        )
        # P95 is element N//20 in descending order, using zero-based ranks.
        keep = 1 + len(requests[i]) * repeats // 20
        group[arm].append(sorted(points, reverse=True)[:keep])
    return ordered


def _p95(points, count):
    point = sorted(points, reverse=True)[count // 20]
    first, delay = point[:2]
    return dict(
        ttft_ms=first,
        queue_ms=delay,
        post_dispatch_ms=first - delay,
        **dict(zip(PHASES, point[2:])),
    )


def _comparison(i, band, count, points, ratio, goals):
    arms = {arm: _p95(points[arm], count) for arm in ARMS}
    value = arms["treatment"]["ttft_ms"]
    rel = ratio - value / arms["control"]["ttft_ms"]
    absolute = (
        None if goals is None else (goals[i]["max_ttft_ms"] - value) / goals[i]["max_ttft_ms"]
    )
    require(
        math.isfinite(rel) and (absolute is None or math.isfinite(absolute)), "invalid tail target"
    )
    return dict(
        workload=i,
        band=band,
        samples=count,
        **arms,
        relative_margin=rel,
        absolute_margin=absolute,
        margin=rel if absolute is None else min(rel, absolute),
    )


def _valid(point, span, traced):
    return (
        type(point) is list
        and len(point) == (6 if traced else 2)
        and all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in point)
        and 0 < point[0] <= span + 1e-8
        and point[1] <= point[0]
        and (not traced or abs(sum(point[1:]) - point[0]) <= 1.01e-6)
    )


def constrain(score, cells, limits, goals, counts, width, groups, *, traced=False):
    """Rebuild margins from the retained data, including each class's original round P95."""
    require(
        type(groups) is list and groups and type(width) is int and width > 0,
        "missing arrival tails",
    )
    repeats = len(cells[0]["trace"]["control"])
    n = sum(counts)
    expected = Counter({k: min(width, n - k * width) for k in range((n + width - 1) // width)})
    by_class = [{arm: [[] for _ in range(repeats)] for arm in ARMS} for _ in cells]
    observed = [0] * len(counts)
    panel = []
    last = (-1, -1)
    for group in groups:
        require(
            type(group) is dict and group.keys() == {"band", "workload", "count", *ARMS},
            "invalid arrival cohort",
        )
        band, i, size = group["band"], group["workload"], group["count"]
        require(
            all(type(v) is int for v in (band, i, size))
            and 0 <= i < len(counts)
            and 0 < size <= expected[band]
            and (band, i) > last,
            "changed arrival cohort",
        )
        expected[band] -= size
        observed[i] += size
        last = band, i
        points = {arm: [] for arm in ARMS}
        keep = min(size, 1 + counts[i] * repeats // 20)
        for arm in ARMS:
            samples = group[arm]
            require(type(samples) is list and len(samples) == repeats, "missing arrival repeats")
            for j, rows in enumerate(samples):
                trace = cells[i]["trace"][arm][j]
                require(
                    type(rows) is list
                    and len(rows) == keep
                    and all(_valid(r, trace["end_ms"] - trace["start_ms"], traced) for r in rows)
                    and rows == sorted(rows, reverse=True),
                    "invalid arrival tail sample",
                )
                points[arm].extend(rows)
                by_class[i][arm][j].extend(rows)
        panel.append(_comparison(i, band, size * repeats, points, limits["ttft_ratio"], goals))
    require(observed == counts and not any(expected.values()), "incomplete arrival cohorts")
    pooled = []
    for i, arms in enumerate(by_class):
        points = {}
        for arm, rounds in arms.items():
            for j, rows in enumerate(rounds):
                require(
                    _p95(rows, counts[i])["ttft_ms"] == cells[i]["trace"][arm][j]["ttft_ms"],
                    "arrival tail disagrees with round P95",
                )
            points[arm] = [r for rows in rounds for r in rows]
        pooled.append(
            _comparison(i, None, counts[i] * repeats, points, limits["ttft_ratio"], goals)
        )
    checks = pooled + panel
    worst = min(checks, key=lambda x: x["margin"])
    score["arrival_tail"] = dict(
        width=width, traced=traced, groups=groups, pooled=pooled, cohorts=panel, worst=worst
    )
    score["margins"][0] = min(score["margins"][0], worst["margin"])
    score["relative_pass"] &= all(c["relative_margin"] >= 0 for c in checks)
    if goals is not None:
        score["absolute_pass"] &= all(c["absolute_margin"] >= 0 for c in checks)


def pin(row):
    return digest([row["content_sha256"], row["request_sha256"], row["arrival_tail"]])


def check_layout(case, panel):
    """Verify group boundaries against the real offer sequence before removing it."""
    require(case.get("traffic") is not None and type(panel) is dict, "unexpected arrival summary")
    width = case["baseline"]["concurrency"]
    sizes = Counter((k // width, i) for k, (i, _) in enumerate(layout(case)))
    groups = panel.get("groups")
    require(
        type(groups) is list
        and all(type(g) is dict for g in groups)
        and [(g.get("band"), g.get("workload"), g.get("count")) for g in groups]
        == [(b, i, sizes[b, i]) for b, i in sorted(sizes)],
        "arrival cohorts disagree with frozen traffic",
    )


def audit(score, protocol, data):
    panel = data.get("arrival_tail")
    require(
        isinstance(panel, dict)
        and data.get("scope") == "service"
        and data.get("request_sha256") == protocol.get("request_sha256")
        and "request_sha256" in data
        and protocol.get("arrival_tail_sha256") == pin(data),
        "unbound arrival tail",
    )
    constrain(
        score,
        data["cells"],
        protocol["limits"],
        protocol.get("baseline_goals"),
        protocol["traffic"]["counts"],
        protocol["control"]["concurrency"],
        panel.get("groups"),
    )
    require(digest(panel) == digest(score["arrival_tail"]), "changed arrival tail summary")


def witness(panel, jobs, rounds):
    """Match the treatment P95 to the exact same ordinal of the paired control.

    The quantile contrast remains between distributions. No raw request,
    absolute clock or off-tail identity needs to enter the ledger.
    """
    worst = panel["worst"]
    band = worst["band"]
    matches = [
        (point, j, pos)
        for j, points in enumerate(rounds["treatment"])
        for pos, point in enumerate(points)
        if jobs[pos][0] == worst["workload"]
        and (band is None or pos // panel["width"] == band)
        and point[0] == worst["treatment"]["ttft_ms"]
    ]
    require(matches, "missing arrival P95 witness")
    point, j, pos = max(matches, key=lambda item: item[0])
    require(_p95([point], 1) == worst["treatment"], "different arrival P95 witness")
    return dict(
        round_index=j + 1,
        ordinal=pos,
        ties=len(matches),
        control=_p95([rounds["control"][j][pos]], 1),
        treatment=worst["treatment"],
    )


def followup(panel, pair=None):
    """Suggest what to inspect; scheduler overlap does not establish a cause."""
    from switch_rewrite_diagnosis import AXES

    worst = panel["worst"]
    if worst["margin"] >= 0:
        return None
    require(pair is not None, "arrival follow-up needs a matched witness")
    c, t = pair["control"], pair["treatment"]
    queue = t["queue_ms"] - c["queue_ms"]
    post = t["post_dispatch_ms"] - c["post_dispatch_ms"]
    focus, axes = "collect_step_clocks", "unknown"
    if t["ttft_ms"] <= c["ttft_ms"]:
        focus = "review_absolute_target_or_tail_order"
    elif queue > max(0, post):
        focus, axes = "check_client_dispatch", "queue"
    elif panel["traced"]:
        delta = [t[k] - c[k] for k in PHASES]
        focus = "review_unclassified_time"
        if delta[1] + delta[2] > max(0, delta[0], delta[3]):
            focus, axes = "check_decode_overlap", "schedule"
        elif delta[0] > max(0, delta[1] + delta[2], delta[3]):
            focus, axes = "check_prefill_schedule", "schedule"
    return dict(
        workload=worst["workload"],
        band=worst["band"],
        focus=focus,
        axes=AXES[axes],
        queue_delta_ms=queue,
        post_dispatch_delta_ms=post,
        matched_pair=pair,
        next_audit="joint arrival-path" if panel["traced"] else "capture_ordered_steps",
        causal=False,
    )
