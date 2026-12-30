"""Pre-register a minimum active-time CPU retest. Never thin the business workload."""

from collections import defaultdict
from itertools import combinations

import switch_feasible_cost as cost
import switch_feasible_policy as policy
import switch_onset_audit as audit
import switch_planner as planner
import switch_query_rewrite as rewrite
from switch_trial import digest, require


def key(row):
    return row["batch"], row["limit"]


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return dict(groups)


def workload(expected):
    current = rewrite.inspect()
    require(digest(current) == digest(expected), "different required query_rewrite benchmark")
    return current


def _tags(pair, decision):
    b, n = key(decision)
    tags = [f"batch_{b}"]
    if decision["eligible"] or pair[0]["prior_action"] == "review_patch":
        # Recheck every viable pair and every prior recommendation, even after a veto.
        tags.append(f"contender_{b}_{n}")
    else:
        if pair[0]["prior_action"] == "inspect_reversal":
            tags.append("reversal")
        passed = [
            any(row["direct"][arm] and row["direct"][arm]["passed"] for arm in ("original", "tail"))
            for row in pair
        ]
        if any(passed):
            tags.append("family_disagreement")
        else:
            tags.append("negative")
    return tags


def minimum(tags, prices):
    """Adapt overlapping monitor groups to the existing exact partition solver.

    A pair can discharge any subset of its obligations at full price. Strictly
    positive prices prevent paying twice for the same pair. The low bits make
    ties deterministic without changing the rank of integer nanosecond totals.
    """
    require(
        tags and tags.keys() == prices.keys() and len(tags) <= 16,
        "expected the bounded first-step panel",
    )
    options = {}
    nodes = set()
    for i, index in enumerate(sorted(tags)):
        labels = tags[index]
        fee = prices[index]
        require(
            type(fee) is int
            and fee > 0
            and 1 <= len(labels) <= 3
            and len(labels) == len(set(labels)),
            "invalid retest cost or obligations",
        )
        nodes.update(labels)
        for size in range(1, len(labels) + 1):
            for subset in combinations(labels, size):
                options[index, subset] = (subset, (fee << len(tags)) + (1 << i))
    solved = planner.cover(sorted(nodes), options, [])
    chosen = sorted(index for index, _ in solved["selected"])
    require(
        len(chosen) == len(set(chosen))
        and {label for index in chosen for label in tags[index]} == nodes,
        "unverified retest cover",
    )
    return chosen


def schedule(source, report, direct):
    required = workload(report["required_workload"])
    pairs = grouped(report["results"])
    require(
        {b for b, _ in pairs} == {x["batch"] for x in required["batches"]},
        "missing CPU control batch",
    )
    decisions = {k: policy.decide(v) for k, v in pairs.items()}
    tags = {k: _tags(pair, decisions[k]) for k, pair in pairs.items()}
    costs = cost.account(source, direct, sorted(pairs))
    prices = {key(c): c["active_ns"] for c in costs["cells"]}
    chosen = minimum(tags, prices)
    prior = cost.account(source, direct, chosen)
    require(
        prior["selected"]["active_ns"] == sum(prices[k] for k in chosen),
        "different minimum cover price",
    )
    return dict(
        decisions=[
            dict(v, tags=tags[k], retest=k in chosen, prior_choice=audit.policy.choose(pairs[k]))
            for k, v in sorted(decisions.items())
        ],
        prior_windows=prior,
        cells=[c for c in source["cells"] if key(c) in chosen],
        required_workload=required,
    )


def windows(workers):
    """Check for repeated raw time windows, including partial copies from the first run."""
    return [tuple(row["stamps"]) for w in workers.values() for row in w["rows"]]


def summarize(plan, workers, history, old_direct, answers):
    modes = plan["modes"]
    require(
        set(workers) == set(modes) and len({w["pid"] for w in workers.values()}) == len(modes),
        "missing or reused CPU process",
    )
    blocks = defaultdict(dict)
    logs = {m: audit.collect(plan, workers[m], m, answers, blocks, {}) for m in modes}
    direct = {m: workers[m] for m in audit.t.DIRECT}
    current = windows(direct)
    require(
        len(current) == len(set(current)) and set(current).isdisjoint(windows(old_direct)),
        "reused CPU clocks",
    )
    rows = []
    for c in plan["cells"]:
        key_blocks = blocks[((c["input"], c["limit"]), True)]
        evidence = audit.policy.compare(list(key_blocks.values()), c["patched"] == c["tail"])
        rows.append(dict(c, direct=evidence))
    old, new = grouped(history["results"]), grouped(rows)
    require(
        set(new) == {key(d) for d in plan["decisions"] if d["retest"]}, "different retest selection"
    )
    choices = [
        dict(
            batch=b,
            limit=n,
            fresh=policy.decide(pair),
            confirmation=policy.confirm(old[b, n], pair),
        )
        for (b, n), pair in sorted(new.items())
    ]
    measured = cost.account(plan, direct, sorted(new))
    return dict(
        schema="switch-feasible-review/v1",
        scope=plan["scope"],
        synthetic=True,
        plan_sha256=digest(plan),
        observations_sha256=digest(workers),
        logs=logs,
        results=rows,
        choices=choices,
        reviewed=sum(c["confirmation"]["review"] for c in choices),
        pairs=16 * len(rows),
        measured_windows=measured["all"],
        prior_windows=plan["prior_windows"],
        required_workload=workload(plan["required_workload"]),
        business_requests_credited=0,
        query_rewrite_measured=False,
        device_requested=False,
        deployment_permitted=False,
        default_enabled=False,
        service_evidence=False,
        quality_accepted=False,
    )
