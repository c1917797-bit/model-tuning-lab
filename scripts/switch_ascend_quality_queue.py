"""Plan one complete three-arm public suite. No scoring, execution or permission."""

from itertools import combinations

import switch_ascend_context as context
from switch_trial import digest, require

DATASETS = context.public.DATASETS
ARMS = context.public.large.ARMS


def _ns(value):
    return type(value) is int and value >= 0


def _row_errors(row, arm, timeout_ns):
    errors = [*row["errors"], *row["reasons"]]
    if not row["roundtrip_exact"] or not row["prompt_preserved"]:
        errors.append("input_changed")
    limit = min(row["context_limit"], arm["max_model_len"], arm["max_position_embeddings"])
    required = row["max_input_tokens"] + row["output_limit"] + row["mtp"]
    if (
        required != row["required_context"]
        or required > limit
        or row["over_limit"]
        or row["over_model_limit"]
    ):
        errors.append("context")
    if row["prefill_over_budget"]:
        errors.append("prefill_over_budget")

    end = total = 0
    for segment in row["segments"]:
        if (
            segment["first"] != end + 1
            or segment["last"] < segment["first"]
            or not _ns(segment["estimated_ns"])
            or segment["estimated_ns"] == 0
        ):
            return errors + ["invalid_segment"]
        end = segment["last"]
        total += segment["estimated_ns"]
    if not end or end != row["count"] or row["rounds"] != 3:
        errors.append("incomplete_suite")
    if total != row["round_ns"] or row["estimated_wall_ns"] != 3 * total:
        errors.append("inconsistent_price")
    if total >= timeout_ns or row["timeout_headroom_ns"] <= 0:
        errors.append("round_timeout")
    return errors


def _price(report, ds):
    issues = []
    wall = cards = 0
    rows = {}
    for name in ARMS:
        arm = report["arms"].get(name)
        if not arm or ds not in arm["datasets"]:
            issues.append(f"{name}.missing_dataset")
            continue
        row = rows[name] = arm["datasets"][ds]
        rates, devices = arm["rates"], arm["devices"]
        errors = _row_errors(row, arm, report["timeout_s"] * context.NS)
        if not (_ns(devices) and devices and _ns(rates["startup_ns"]) and _ns(rates["release_ns"])):
            errors.append("invalid_lifecycle")
        if errors:
            issues.extend(f"{name}.{error}" for error in dict.fromkeys(errors))
            continue
        # A separate invocation opens and closes one engine on each arm for every suite.
        ns = rates["startup_ns"] + row["estimated_wall_ns"] + rates["release_ns"]
        wall += ns
        cards += ns * devices
    if not issues:
        if len({(r["count"], r["output_limit"], r["raw_prompt"]) for r in rows.values()}) != 1:
            issues.append("unpaired_suite")
        for key in ("rendered_sha256", "input_ids_sha256"):
            if rows["new_native"][key] != rows["new_optimized"][key]:
                issues.append(f"unpaired_{key}")
    return issues, wall, cards


def _best(costs, wall_ns, card_ns):
    # Four public suites give at most sixteen subsets. Retain the canonical tie order.
    for size in range(len(costs), 0, -1):
        choices = []
        for group in combinations(costs, size):
            wall = sum(costs[ds][0] for ds in group)
            cards = sum(costs[ds][1] for ds in group)
            if wall < wall_ns and cards <= card_ns:
                choices.append((cards, wall, group))
        if choices:
            return min(choices, key=lambda x: x[:2])[2]
    return ()


def select(report, *, wall_ns, card_ns, completed=(), blocked=()):
    """Select for one candidate and its own history. Reprice after each settled attempt."""
    require(
        report["schema"] == context.SCHEMA
        and report["scope"] == "offline_capacity"
        and type(report["timeout_s"]) is int
        and report["timeout_s"] > 0,
        "need an offline public context report",
    )
    available = report["available_ns"]
    require(
        _ns(wall_ns) and _ns(card_ns) and (available is None or _ns(available)),
        "invalid remaining budget",
    )
    if available is not None:
        wall_ns = min(wall_ns, available)
    done = set(completed)
    failed = (
        dict(blocked) if isinstance(blocked, dict) else dict.fromkeys(blocked, "previous_failure")
    )
    require(
        (done | failed.keys()) <= set(DATASETS)
        and done.isdisjoint(failed)
        and all(type(reason) is str and reason.strip() for reason in failed.values()),
        "invalid per-candidate suite history",
    )
    pending = {}
    costs = {}
    for ds in DATASETS:
        if ds in done:
            continue
        if ds in failed:
            pending[ds] = [failed[ds]]
        elif ds in report["pending"]:
            pending[ds] = [report["pending"][ds]]
        elif not report["arms"]:
            pending[ds] = report["reasons"] or ["missing_arms"]
        else:
            issues, wall, cards = _price(report, ds)
            if not issues:
                if wall >= wall_ns:
                    issues.append("authorization_window")
                if cards > card_ns:
                    issues.append("insufficient_card_time")
            if issues:
                pending[ds] = issues
            else:
                costs[ds] = (wall, cards)

    group = _best(costs, wall_ns, card_ns)
    selected = group[0] if group else None
    for ds in costs:
        if ds != selected:
            pending[ds] = ["queued" if ds in group else "deferred_budget"]
    wall, cards = costs.get(selected, (0, 0))
    return dict(
        next_dataset=selected,
        pending=pending,
        estimated_wall_ns=wall,
        estimated_card_ns=cards,
        coverage=len(group),
        preflight_sha256=digest(report),
        device_requested=False,
        quality_measured=False,
        public_quality_pass=False,
        deployment_permitted=False,
    )
