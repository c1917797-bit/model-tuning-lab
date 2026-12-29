"""Reprice graph implementations and incremental interactions using reviewed effort."""

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import date, timedelta
import json
import math
from pathlib import Path
import re
import statistics

from switch_arch import _cost
from switch_trial import digest, require

PHASES = ("development", "compile", "integration", "rework")


def _unique(items):
    require(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def _load(value):
    if isinstance(value, dict):
        return deepcopy(value)
    return json.loads(Path(value).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)


def _day(text):
    require(
        isinstance(text, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", text), "expected YYYY-MM-DD"
    )
    return date.fromisoformat(text)


def _costs(catalog):
    require(
        catalog.get("reviewed") is True
        and catalog.get("cost_unit") == "hours"
        and isinstance(catalog.get("evidence"), str)
        and catalog["evidence"].strip(),
        "need reviewed implementation costs in hours",
    )
    costs = {(name,): _cost(o["cost"]) for name, o in catalog["options"].items()}
    for a, b, cost in catalog["interactions"]:
        pair = tuple(sorted((a, b)))
        require(
            a != b and (a,) in costs and (b,) in costs and pair not in costs,
            "unknown or duplicate pair",
        )
        costs[pair] = None if cost is None else _cost(cost)
    return costs


def _observation(row, costs, catalog_sha):
    require(
        isinstance(row, dict)
        and set(row)
        == {
            "id",
            "task",
            "author",
            "completed_on",
            "catalog_sha256",
            "evidence_sha256",
            "terms",
            "basis",
            "hours",
            "total_hours",
        },
        "invalid effort fields",
    )
    for field in ("id", "task", "author"):
        require(
            isinstance(row[field], str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", row[field]),
            "invalid " + field,
        )
    require(
        row["catalog_sha256"] == catalog_sha
        and isinstance(row["evidence_sha256"], str)
        and re.fullmatch("[a-f0-9]{64}", row["evidence_sha256"])
        and row["evidence_sha256"] != "0" * 64,
        "unbound effort",
    )
    terms = row["terms"]
    require(
        isinstance(terms, list) and len(terms) in (1, 2) and all(isinstance(t, str) for t in terms),
        "invalid effort terms",
    )
    key = tuple(sorted(terms))
    require(key in costs and costs[key] is not None, "unknown or mutually exclusive terms")
    require(
        row["basis"] == ("standalone" if len(terms) == 1 else "incremental"),
        "only incremental effort belongs to an interaction",
    )
    hours = row["hours"]
    require(isinstance(hours, dict) and set(hours) == set(PHASES), "missing effort component")
    total = sum(_cost(hours[k]) for k in PHASES)
    require(
        total > 0
        and math.isfinite(total)
        and math.isclose(total, _cost(row["total_hours"]), abs_tol=1e-9, rel_tol=1e-10),
        "invalid total hours",
    )
    return key, total


def calibrate(catalog, effort=None, *, before=None):
    """Return a fresh catalog. No observed row is allowed to modify compatibility."""
    catalog = _load(catalog)
    costs = _costs(catalog)
    pin = digest(catalog)
    output = dict(
        catalog=catalog,
        catalog_sha256=pin,
        calibrated_sha256=pin,
        changes=[],
        excluded=[],
        effort_sha256=None,
        before=None,
        deployment_permitted=False,
    )
    if effort is None:
        return output
    data = _load(effort)
    require(
        isinstance(data, dict)
        and set(data) == {"schema", "catalog_sha256", "before", "observations", "reviews"}
        and data.get("schema") == "switch-effort/v1"
        and data.get("catalog_sha256") == pin
        and isinstance(data.get("observations"), list)
        and isinstance(data.get("reviews"), dict),
        "invalid effort bundle or catalog drift",
    )
    cutoff = _day(data.get("before"))
    if before is not None:
        cutoff = min(cutoff, _day(before))
    today = date.today()
    # "before" is exclusive. Never expire a frozen observation at replay time.
    require(cutoff > date.min, "empty effort window")
    as_of = min(today, cutoff - timedelta(days=1))
    output.update(effort_sha256=digest(data), before=cutoff.isoformat())
    grouped = defaultdict(list)
    ids, evidence, assignments = set(), set(), set()
    for row in data["observations"]:
        key, total = _observation(row, costs, pin)
        name, raw = row["id"], row["evidence_sha256"]
        require(
            name not in ids and raw not in evidence and (row["task"], key) not in assignments,
            "duplicate observation, evidence or task/term",
        )
        ids.add(name)
        evidence.add(raw)
        assignments.add((row["task"], key))
        day = _day(row["completed_on"])
        review = data["reviews"].get(name)
        reason = None
        if review is None:
            reason = "unreviewed"
        else:
            require(
                isinstance(review, dict) and review.get("sha256") == digest(row),
                "reviewed evidence changed",
            )
            state = review.get("state")
            require(state in ("adopted", "pending", "declined", "retired"), "unknown review state")
            if state != "adopted":
                reason = state
            else:
                reviewer = review.get("reviewer")
                require(
                    isinstance(reviewer, str)
                    and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", reviewer)
                    and reviewer != row["author"],
                    "need independent review",
                )
                decision, expiry = _day(review.get("reviewed_on")), _day(review.get("review_by"))
                require(day <= decision <= expiry, "invalid review timeline")
                if decision >= cutoff or decision > today:
                    reason = "not_yet_available"
                elif expiry < as_of:
                    reason = "expired"
        if reason:
            output["excluded"].append(dict(id=name, reason=reason))
            continue
        grouped[key].append((row, total))
    require(set(data["reviews"]) <= ids, "orphan review")
    for key, observations in sorted(grouped.items()):
        # An expert estimate supplies one prior observation. Use the median of
        # independent totals to limit sensitivity to an isolated long rebuild.
        n = len(observations)
        center = statistics.median(v for _, v in observations)
        new = _cost((costs[key] + n * center) / (n + 1))
        if len(key) == 1:
            catalog["options"][key[0]]["cost"] = new
        else:
            for pair in catalog["interactions"]:
                if tuple(sorted(pair[:2])) == key:
                    pair[2] = new
        output["changes"].append(
            dict(
                terms=list(key),
                prior_hours=costs[key],
                median_hours=center,
                calibrated_hours=new,
                delta_hours=new - costs[key],
                tasks=n,
                mean_phase_hours={
                    k: statistics.mean(r["hours"][k] for r, _ in observations) for k in PHASES
                },
                sources=[
                    dict(
                        id=r["id"],
                        task=r["task"],
                        evidence_sha256=r["evidence_sha256"],
                        review_sha256=digest(r),
                    )
                    for r, _ in observations
                ],
            )
        )
    output["calibrated_sha256"] = digest(catalog)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("catalog")
    cli.add_argument("--effort")
    cli.add_argument("--before")
    args = cli.parse_args()
    print(
        json.dumps(
            calibrate(args.catalog, args.effort, before=args.before),
            indent=2,
            allow_nan=False,
            ensure_ascii=False,
        )
    )
